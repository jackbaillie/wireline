"""Ingest scheduled web-agent reports from the results repo as items.

Any web agent with scheduled tasks (Grok Bot routines, ChatGPT scheduled tasks, Claude, ...)
commits one Markdown report per run to ``reports/<YYYY-MM-DD>/<producer>-<topic>.md`` (a rerun
adds ``-<n>``). The report starts with frontmatter (``producer``, ``topic``, ``date``,
``window_start``, ``window_end``) and ends with one fenced ``json`` block
``{"findings": [...]}``. Each finding becomes one raw ``agent_report`` item; the next scoring
pass judges it against your profile like any other item. See docs/scheduled-agents.md.

Reports are read from the committed ``origin/<branch>`` tree, so ingest never touches the
clone's checked-out branch or working files.

Idempotent twice over: item ids are stable (finding URL + title), an existing item is never
rewritten, and ``agent_reports.json`` in the state directory records every consumed report by
content hash. An invalid report is not consumed: it raises one Telegram Errors alert per file
version and is retried on every run, so a corrected file or a ``-2`` rerun is picked up.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from . import results_repo
from .brief_engine import _NO_FETCH_URL_RE, AMBIENT_MAX_ARTICLES, AMBIENT_SOURCE_CHARS
from .schema import IntelItem, utcnow
from .store import ItemStore

SOURCE_KIND = "agent_report"
REPORTS_DIR = "reports"
STATE_FILE = "agent_reports.json"
LOOKBACK_DAYS = 3
REPORT_FIELDS = ("producer", "topic", "date", "window_start", "window_end")
FIELDS = ("title", "url", "author", "posted_at", "project", "what", "why", "evidence", "trial")
_TEXT_FIELDS = ("what", "why", "evidence", "trial")
# `<producer>-<topic>.md`, or `<producer>-<topic>-<n>.md` for a rerun. The name alone cannot tell
# a rerun from a topic ending in digits (`grok-gpt-5.md`), so the frontmatter decides.
_REPORT_NAME = re.compile(r"^[a-z0-9]+-[a-z0-9-]+\.md$")
_PRODUCER, _TOPIC = re.compile(r"[a-z0-9]+"), re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_FRONTMATTER = re.compile(r"---\n(.*?)\n---[ \t]*(?:\n|$)", re.S)
# The block must be the LAST thing in the file: the last ```json fence, then only whitespace.
_FINAL_BLOCK = re.compile(r"```json[ \t]*\n(.*)\n```\s*", re.S)


class ReportError(ValueError):
    """The report cannot be ingested at all (name, frontmatter or JSON block)."""


@dataclass
class RunResult:
    reports: list[str] = field(default_factory=list)   # consumed this run
    invalid: dict[str, str] = field(default_factory=dict)  # relpath -> reason
    created: list[IntelItem] = field(default_factory=list)
    existing: int = 0
    skipped: list[str] = field(default_factory=list)   # invalid-finding reasons
    alert_failed: bool = False


def _utc(value: str) -> datetime:
    """An ISO-8601 time in UTC; ValueError for anything unparseable or out of range."""
    try:
        stamp = datetime.fromisoformat(value)
        return (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"time out of range: {value!r}") from exc


def parse_report(name: str, text: str, day: str) -> dict[str, str]:
    """The report's frontmatter, checked against its file name and folder date."""
    if _REPORT_NAME.match(name) is None:
        raise ReportError("file name is not <producer>-<topic>[-<n>].md")
    match = _FRONTMATTER.match(text)
    if match is None:
        raise ReportError("no --- frontmatter block at the top")
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line.strip():
            continue
        key, colon, value = line.partition(":")
        if not colon:
            raise ReportError(f"frontmatter line is not key: value: {line[:60]!r}")
        meta[key.strip()] = value.strip().strip("'\"")
    missing = [key for key in REPORT_FIELDS if not meta.get(key)]
    if missing:
        raise ReportError("frontmatter missing " + ", ".join(missing))
    if meta["date"] != day:
        raise ReportError(f"date {meta['date']} is not the folder date {day}")
    producer, topic = meta["producer"], meta["topic"]
    if not (_PRODUCER.fullmatch(producer) and _TOPIC.fullmatch(topic)):
        raise ReportError("producer/topic must be lowercase letters, digits and dashes")
    stem = name[:-len(".md")]
    if stem != f"{producer}-{topic}" and not re.fullmatch(
            rf"{re.escape(producer)}-{re.escape(topic)}-\d+", stem):
        raise ReportError("producer/topic do not match the file name")
    try:
        start, end = _utc(meta["window_start"]), _utc(meta["window_end"])
    except ValueError as exc:
        raise ReportError("window_start/window_end are not ISO-8601 times") from exc
    if start >= end:
        raise ReportError("window_start is not before window_end")
    return meta


def parse_findings(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """``(findings, skip reasons)`` from the report's final JSON block.

    Raises ``ReportError`` when the block is missing, is not the last thing in the file, is not
    JSON, or has no ``findings`` list. A finding with missing or malformed fields is kept (a bad
    link or date never drops it); only an entry with no content at all is skipped.
    """
    start = text.rfind("```json")
    match = _FINAL_BLOCK.fullmatch(text[start:]) if start >= 0 else None
    if match is None:
        raise ReportError("no ```json block at the end of the file")
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise ReportError(f"JSON block does not parse: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("findings"), list):
        raise ReportError('JSON block is not {"findings": [...]}')
    findings: list[dict[str, Any]] = []
    skipped: list[str] = []
    for number, raw in enumerate(data["findings"], start=1):
        try:
            findings.append(_finding(raw))
        except ValueError as exc:
            title = raw.get("title") if isinstance(raw, dict) else None
            skipped.append(f"finding {number} ({str(title or '?')[:60]}): {exc}")
    return findings, skipped


def _http(value: object) -> str:
    text = " ".join(value.split()) if isinstance(value, str) else ""
    return text if text.lower().startswith(("http://", "https://")) else ""


def _clip_title(text: str, limit: int = 90) -> str:
    return text if len(text) <= limit else text[:limit - 1].rsplit(" ", 1)[0] + "…"


def _finding(raw: object) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("not an object")
    finding: dict[str, Any] = {key: " ".join(raw[key].split()) if isinstance(raw.get(key), str)
                               else "" for key in FIELDS}
    if not finding["title"]:
        finding["title"] = _clip_title(finding["what"] or finding["why"])
    if not finding["title"] and not any(finding[key] for key in _TEXT_FIELDS):
        raise ValueError("no title or content")
    finding["url"] = _http(finding["url"])
    links = raw.get("links") if isinstance(raw.get("links"), list) else []
    finding["links"] = [url for url in dict.fromkeys(map(_http, links)) if url]
    try:
        finding["posted_at"] = _utc(finding["posted_at"])
    except ValueError:
        finding["posted_at"] = None
    finding["project"] = finding["project"].lower()
    return finding


def native_id(finding: Mapping[str, Any]) -> str:
    """Stable per finding: its URL (or first link) plus the title (one page can carry two)."""
    anchor = finding["url"] or next(iter(finding["links"]), "")
    return hashlib.sha256(f"{anchor}\n{finding['title']}".encode("utf-8")).hexdigest()[:24]


def render_text(finding: Mapping[str, Any], producer: str) -> str:
    project = finding["project"] or "none given"
    labels = (("what", "What"),
              ("why", f"Why it fits ({producer}'s pitch; suggested project: {project})"),
              ("evidence", "Evidence"), ("trial", "Smallest trial"))
    lines = [f"{label}: {finding[key]}" for key, label in labels if finding[key]]
    if finding["url"]:
        when = f", {finding['posted_at']:%d %b %Y}" if finding["posted_at"] else ""
        lines.append(f"Source: {finding['author'] or 'unknown author'}{when}: {finding['url']}")
    if finding["links"]:
        lines.append("Links:")
        lines.extend(f"- {link}" for link in finding["links"])
    return "\n".join(lines)


def build_item(finding: Mapping[str, Any], meta: Mapping[str, str], relative: str,
               report_url: str) -> IntelItem:
    # No usable source link: point at the first other link, else the report itself.
    url = finding["url"] or next(iter(finding["links"]), "") or report_url
    return IntelItem(
        source=f"agent-report:{meta['producer']}",
        source_kind=SOURCE_KIND,
        native_id=native_id(finding),
        title=finding["title"],
        url=url,
        author=finding["author"] or None,
        text=render_text(finding, meta["producer"]),
        published_at=finding["posted_at"] or _utc(meta["window_end"]),
        provenance={"agent_report": {
            "report": relative,
            "report_url": report_url,
            "producer": meta["producer"],
            "topic": meta["topic"],
            "suggested_project": finding["project"],
            "window_start": meta["window_start"],
            "window_end": meta["window_end"],
            "links": list(finding["links"]),
        }},
    )


def linked_articles(links: list[str], fetch: Callable[..., Optional[dict]]) -> list[dict]:
    """The first readable non-X links, stored so the deep reader sees the primary sources.

    Best effort: a failed fetch is skipped.
    """
    articles: list[dict] = []
    for link in links:
        if len(articles) >= AMBIENT_MAX_ARTICLES:
            break
        if _NO_FETCH_URL_RE.match(link):
            continue
        try:
            article = fetch(link, max_chars=AMBIENT_SOURCE_CHARS)
        except Exception:  # noqa: BLE001 - one bad link never blocks the finding
            continue
        if isinstance(article, dict) and (article.get("text") or "").strip():
            articles.append(article)
    return articles


def report_paths(repo: Path, rev: str, today: date, *,
                 days: int = LOOKBACK_DAYS) -> list[tuple[str, str]]:
    """``(folder date, repo path)`` of every report committed at ``rev`` in the last ``days`` UTC
    dates, oldest first. Read from git, so the checkout's working files never matter."""
    found: list[tuple[str, str]] = []
    for offset in range(days - 1, -1, -1):
        day = (today - timedelta(days=offset)).isoformat()
        found.extend((day, path) for path in
                     results_repo.list_files(repo, rev, f"{REPORTS_DIR}/{day}")
                     if path.endswith(".md"))
    return found


def load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("consumed", {})
    data.setdefault("alerted", {})
    return data


def save_state(state: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def ingest(
    store: Optional[ItemStore],
    repo: Path,
    state_path: Path,
    *,
    ref: str,
    today: date,
    report_url: Callable[[str], str],
    alert: Callable[[str], bool],
    fetch: Optional[Callable[..., Optional[dict]]] = None,
    log: Callable[[str], object] = print,
    days: int = LOOKBACK_DAYS,
    dry_run: bool = False,
) -> RunResult:
    """Consume every new or changed report from the last ``days`` dates on ``origin/<ref>``
    (else the local ``<ref>``).

    ``dry_run`` parses and reports only: no writes, ledger, fetch or alert; ``store`` may be None.
    Otherwise ``store`` is required; findings already in it are left untouched.
    """
    if store is None and not dry_run:
        raise ValueError("a live ingest needs a store")
    state = load_state(state_path)
    result = RunResult()
    rev = results_repo.revision(repo, ref)
    if rev is None:
        log(f"[agent-reports] branch {ref} not found in {repo}; nothing to read")
        return result
    for day, relative in report_paths(repo, rev, today, days=days):
        data = results_repo.read_bytes(repo, rev, relative)
        if data is None:
            continue
        digest = hashlib.sha256(data).hexdigest()
        if state["consumed"].get(relative, {}).get("sha256") == digest:
            continue
        try:
            try:
                text = data.decode("utf-8").replace("\r\n", "\n")
            except UnicodeDecodeError as exc:
                raise ReportError(f"not valid UTF-8 text (byte {exc.start})") from exc
            meta = parse_report(relative.rsplit("/", 1)[-1], text, day)
            findings, skipped = parse_findings(text)
        except ReportError as exc:
            reason = str(exc)
            result.invalid[relative] = reason
            log(f"[agent-reports] {relative}: not ingested: {reason}")
            if dry_run or state["alerted"].get(relative, {}).get("sha256") == digest:
                continue
            message = (f"Agent report {relative} was not ingested: {reason}. Its findings stay "
                       "out of Wireline until the file is fixed or the agent writes a rerun "
                       "(<producer>-<topic>-2.md); the next run retries.")
            if alert(message):
                state["alerted"][relative] = {"sha256": digest, "at": utcnow().isoformat(),
                                              "reason": reason}
            else:
                result.alert_failed = True
            continue
        for reason in skipped:
            log(f"[agent-reports] {relative}: skipped {reason}")
        result.skipped.extend(f"{relative}: {reason}" for reason in skipped)
        url = report_url(relative)
        new = 0
        seen: set[str] = set()
        for finding in findings:
            item = build_item(finding, meta, relative, url)
            if item.id in seen:
                continue
            seen.add(item.id)
            if store is not None and store.get_item(item.id) is not None:
                result.existing += 1
                continue
            if not dry_run:
                if fetch is not None:
                    articles = linked_articles(finding["links"], fetch)
                    if articles:
                        item.enrichment["linked_articles"] = articles
                store.upsert_item(item)  # type: ignore[union-attr]
            result.created.append(item)
            new += 1
        log(f"[agent-reports] {relative}: {len(findings)} finding(s), {new} new, "
            f"{len(skipped)} skipped")
        result.reports.append(relative)
        if not dry_run:
            state["consumed"][relative] = {"sha256": digest, "at": utcnow().isoformat(),
                                           "findings": len(findings), "new": new,
                                           "skipped": len(skipped)}
            state["alerted"].pop(relative, None)
    if not dry_run:
        save_state(state, state_path)
    return result
