#!/usr/bin/env python3
"""Offline end-to-end demo: sample X, YouTube, feed and agent-report items -> store -> scores and
briefs -> triage -> Telegram alerts and proposals filed into three sample repos -> wiki pages ->
MCP queries over all of it -> the daily brief.

Runs the real pipeline code (``project_index`` facts, ``ItemStore``, ``ProfileScorer``,
``inbox_analysis.analyse_store``, ``triage.run_triage`` with automatic project filing,
``wiki_update.run_update``, ``delivery.build_digest``, the MCP server's ``call_tool`` and
``newsletter.run_newsletter``) on the sample items in ``examples/demo/``. Only the model and the
Telegram sender are replaced: a deterministic stand-in scores with the keyword rules in
``examples/demo/about-me.md`` and answers the index, selection, brief, triage, wiki and daily
brief prompts with contract-valid output (the canned answers live in
``examples/demo/answers.json``); a stand-in Telegram sender records each alert in ``--out`` and
prints it. The three sample project repos, their project map and the wiki are created inside
``--out``. No ``.env``, network or delivery channel is used, and nothing is written outside
``--out``.

    python3 scripts/demo.py --out .wireline-demo
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from intel import (  # noqa: E402
    brief_engine, delivery, inbox_analysis, mcp_server, newsletter, project_delivery,
    project_index, selection, triage, wiki_update,
)
from intel.brief_engine import _LANE_WEBHOOK, SAVE_KINDS, ProjectRouting  # noqa: E402
from intel.focus import FocusRegistry  # noqa: E402
from intel.project_delivery import discover_project_targets  # noqa: E402
from intel.schema import IntelItem  # noqa: E402
from intel.scorer import ProfileScorer  # noqa: E402
from intel.store import ItemStore  # noqa: E402

DEMO_DIR = REPO / "examples" / "demo"
ITEMS_PATH = DEMO_DIR / "items.json"
#: The demo reader's about-me: the scoring profile, the selection snippet and triage's ABOUT ME.
ABOUT_PATH = DEMO_DIR / "about-me.md"
ANSWERS_PATH = DEMO_DIR / "answers.json"
#: The sample project repos, copied into --out and committed there.
PROJECTS_SRC = DEMO_DIR / "projects"
DEMO_PROJECTS = ("software-factory", "detection-rules", "vuln-research")
DB_NAME = "wireline-demo.sqlite3"
TELEGRAM_NAME = "telegram.md"
#: The digest lists items scored at least this high.
DIGEST_SCORE = 6.0
#: A fixed "now" for the project index and a fixed "today" for the wiki, so neither depends on
#: the clock.
DEMO_NOW = datetime(2026, 11, 21, 8, 0, tzinfo=timezone.utc)
DEMO_TODAY = DEMO_NOW.date().isoformat()
#: The host label on the demo's filing receipts, instead of this machine's hostname.
DEMO_HOST = "local"
#: The daily brief's title, as the pipeline's runner names it.
BRIEF_TITLE = f"Daily Brief — {DEMO_TODAY}"
#: The queries the demo sends to the MCP server, as a coding agent would.
ITEMS_QUERY = "nginx"
WIKI_QUERY = "comments"
#: Wiki area the stand-in write-up model picks for each demo topic tag (else the metadata hint).
TOPIC_AREAS = {"security": "security", "ai": "ai", "software": "software"}

_WEIGHT_RE = re.compile(r"^- weight ([+-]\d+): (.+)$")
_TOPIC_RE = re.compile(r"^- topic ([a-z0-9-]+): (.+)$")
_ITEM_HEADER_RE = re.compile(r"^ITEM (\d+):$", re.MULTILINE)
#: One candidate header of a queue-judgement batch: its index and title.
_CANDIDATE_RE = re.compile(r"^\[(\d+)\] source_kind=\S+ \| author=.* \| title=(.*)$", re.MULTILINE)
_SOURCE_RE = re.compile(r"^SOURCE: .* — (\S+)$", re.MULTILINE)
#: One story row of the daily brief prompt: its published timestamp and source link.
_STORY_RE = re.compile(
    r"^- \[\d+\] [^\n]*\n  published: (\S+)\n  captured: [^\n]*\n  material: .*?\n  link: (\S+)$",
    re.MULTILINE | re.DOTALL,
)
_PROJECT_RE = re.compile(r"^PROJECT: (\S+)$", re.MULTILINE)
_TRIAGE_ITEMS_RE = re.compile(r"^## ITEMS \(\d+; one JSON object per line\)\n\n", re.MULTILINE)
_INPUT_MARK = "\nINPUT:\n"

#: Knobs the pipeline reads at call time, pinned so an inherited environment cannot change the run.
#: Selection runs the default queue judgement. Per-source decisions are off: each brief carries the
#: reader's verdict, and batch triage turns verdicts into urgent alerts and proposals with an
#: importance.
_DEMO_ENV = {
    "SELECTION_ENABLED": "1",
    "SELECTION_TOURNAMENT": "1",
    "SELECTION_AUTO_BRIEF_FLOOR": "8",
    "SELECTION_CHUNKS": "1",
    "SELECTION_HEAT_ITEM_CHARS": "4500",
    "SELECTION_WINDOW_HOURS": "24",
    "SELECTION_BACKLOG_PER_RUN": "20",
    "SELECTION_BACKLOG_FLOOR": "6",
    "SELECTION_BACKLOG_SOURCES": "github",
    "SOURCE_DECISIONS_ENABLED": "0",
    "NEWSLETTER_FROM_BRIEFS": "1",
    "FEED_SUMMARIES_ENABLED": "1",
    "INBOX_ANALYSIS_EXCLUDE_SOURCES": "",
    "SCORER_BATCH_SIZE": "8",
    "TRIAGE_GENERAL_PUSHES": "0",
    "X_LIST_IDS": "",
}

#: Git settings for the sample repos: no user or system config (hooks, signing), fixed identity.
_GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Wireline demo",
    "GIT_AUTHOR_EMAIL": "demo@example.com",
    "GIT_COMMITTER_NAME": "Wireline demo",
    "GIT_COMMITTER_EMAIL": "demo@example.com",
    "GIT_AUTHOR_DATE": "2026-11-21T08:00:00+00:00",
    "GIT_COMMITTER_DATE": "2026-11-21T08:00:00+00:00",
}


# --- the stand-in model -------------------------------------------------------------------------


def _phrases(text: str) -> list[str]:
    return [p.strip().lower() for p in text.split(",") if p.strip()]


class KeywordRules:
    """The ``## Demo scoring rules`` of the demo about-me: weighted phrases and topic phrases."""

    def __init__(self, profile_text: str) -> None:
        self.weights: list[tuple[str, int]] = []
        self.topics: list[tuple[str, list[str]]] = []
        for line in profile_text.splitlines():
            if match := _WEIGHT_RE.match(line.strip()):
                self.weights += [(p, int(match.group(1))) for p in _phrases(match.group(2))]
            elif match := _TOPIC_RE.match(line.strip()):
                self.topics.append((match.group(1), _phrases(match.group(2))))
        if not self.weights:
            raise ValueError("the demo about-me has no `- weight ...` scoring rules")

    def judge(self, text: str) -> tuple[float, str, str]:
        """``(score, reason, topic_tag)`` for one item's text."""
        lowered = text.lower()
        matched = [(phrase, weight) for phrase, weight in self.weights if phrase in lowered]
        score = float(max(0, min(10, 1 + sum(weight for _p, weight in matched))))
        topic = next(
            (tag for tag, phrases in self.topics if any(p in lowered for p in phrases)), "other"
        )
        if matched:
            reason = "Matches the profile on: " + ", ".join(
                f"{phrase} ({weight:+d})" for phrase, weight in matched
            ) + "."
        else:
            reason = "No profile phrase matched. FYI only."
        return score, reason, topic


class StandInScorer:
    """An ``LLMClient`` for ``ProfileScorer``: answers the real scoring prompts by keyword rules."""

    def __init__(self, rules: KeywordRules) -> None:
        self.rules = rules
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if "CONTENT ITEMS:" in user:
            section = user.split("CONTENT ITEMS:", 1)[1]
            headers = list(_ITEM_HEADER_RE.finditer(section))
            answers = []
            for n, header in enumerate(headers):
                end = headers[n + 1].start() if n + 1 < len(headers) else len(section)
                score, reason, topic = self.rules.judge(section[header.end():end])
                answers.append({"item": int(header.group(1)), "relevance_to_me": score,
                                "reason": reason, "topic_tag": topic})
            return json.dumps(answers)
        score, reason, topic = self.rules.judge(user.split("CONTENT ITEM:", 1)[-1])
        return json.dumps({"relevance_to_me": score, "reason": reason, "topic_tag": topic})


class StandInModel:
    """The completion callable for the project index, ``analyse_store``, ``run_triage``,
    ``wiki_update`` and ``run_newsletter``: index drafts, selection JSON, briefs with reader
    verdicts, the triage reply, the wiki's write-up, filing and summary replies, and the daily
    brief."""

    def __init__(self, store: Optional[ItemStore], answers: dict) -> None:
        self.store = store
        self.answers = answers
        #: Queue judgement: candidates judged and picks returned across all batches.
        self.judged = 0
        self.picks = 0
        self.calls: dict[str, int] = {}
        #: item id -> the reader verdict this stand-in returned in that item's brief.
        self.verdicts: dict[str, dict] = {}
        #: item id -> the triage bucket this stand-in returned.
        self.buckets: dict[str, str] = {}
        self._proposal_of = {
            item_id: proposal
            for proposal in answers["triage"]["proposals"]
            for item_id in proposal["source_item_ids"]
        }

    def __call__(self, prompt: str, *, purpose: str, timeout: int = 0,
                 image: Optional[Path] = None) -> tuple[bool, str, str]:
        self.calls[purpose] = self.calls.get(purpose, 0) + 1
        if purpose == "setup":
            return self._index(prompt)
        if purpose == "selection":
            return True, self._select(prompt), ""
        if purpose == "brief":
            return self._brief(prompt)
        if purpose == "triage":
            return True, self._triage(prompt), ""
        if purpose == "wiki_writeup":
            return True, self._writeups(_wiki_input(prompt)), ""
        if purpose == "wiki_filing":
            return True, self._filing(_wiki_input(prompt)), ""
        if purpose == "wiki_summary":
            return True, self._summary(_wiki_input(prompt)), ""
        if purpose == "newsletter":
            return True, self._newsletter(prompt), ""
        return False, "", f"the demo stand-in model has no answer for purpose {purpose!r}"

    def _index(self, prompt: str) -> tuple[bool, str, str]:
        match = _PROJECT_RE.search(prompt)
        drafted = self.answers["index"].get(match.group(1)) if match else None
        if drafted is None:
            return False, "", "the demo stand-in model has no index answer for this project"
        return True, json.dumps(drafted), ""

    def _select(self, prompt: str) -> str:
        """One queue-judgement batch: pick the canned ``selection`` items it holds.

        Candidates are matched by title, so the batch's shuffled order never changes the answer;
        picks follow the canned order so their ranks are stable."""
        titles = {" ".join(item.title.split()): item.id
                  for item in self.store.list_items(limit=self.store.count_items())}
        batch = [(titles.get(m.group(2).strip()), int(m.group(1)))
                 for m in _CANDIDATE_RE.finditer(prompt)]
        index_of = dict(batch)
        chosen = [(index_of[item_id], why)
                  for item_id, why in self.answers["selection"].items() if item_id in index_of]
        self.judged += len(batch)
        self.picks += len(chosen)
        return json.dumps({"picks": [
            {"i": index, "tags": ["actionable"], "why": why} for index, why in chosen
        ]})

    def _brief(self, prompt: str) -> tuple[bool, str, str]:
        match = _SOURCE_RE.search(prompt)
        item = self._item_by_url(match.group(1)) if match else None
        if item is None:
            return False, "", "the demo stand-in model could not find the prompt's source"
        reason = str(item.provenance.get("relevance_reason") or "").strip()
        prose = f"{(item.summary or item.title).strip()}\n\n{reason}"
        verdict = self._verdict(item)
        self.verdicts[item.id] = verdict
        handoff: dict = {"results": [], **verdict}
        if item.source_kind in SAVE_KINDS:
            handoff["filing"] = None
            handoff["tags"] = []
        block = json.dumps(handoff, indent=2, ensure_ascii=False)
        return True, f"{prose}\n\n```json\n{block}\n```", ""

    def _verdict(self, item: IntelItem) -> dict:
        """The reader's verdict: a proposal for the project whose triage proposal cites the item,
        else worth knowing (saves and canned items) or ignore, with the item's owning project."""
        proposal = self._proposal_of.get(item.id)
        project = self.answers["reader_projects"].get(item.id, "")
        if proposal is not None:
            lead = re.split(r"(?<=[.!?])\s+", proposal["proposal"])[0]
            return {"verdict": "proposal", "project": proposal["project"],
                    "show_me": proposal["show_me"], "lead": lead}
        known = item.id in self.answers["triage"]["items"] or item.source_kind in SAVE_KINDS
        return {"verdict": "worth_knowing" if known else "ignore", "project": project,
                "show_me": False, "lead": ""}

    def _triage(self, prompt: str) -> str:
        """The batch triage reply from the canned answers, keyed back to the prompt's aliases."""
        canned = self.answers["triage"]
        section = _TRIAGE_ITEMS_RE.split(prompt, maxsplit=1)[1]
        aliases: dict[str, str] = {}
        for line in section.splitlines():
            if not line.startswith("{"):
                break
            entry = json.loads(line)
            item = self._item_by_url(entry["url"])
            if item is not None:
                aliases[item.id] = entry["id"]
        rows = []
        for item_id, alias in aliases.items():
            answer = canned["items"].get(item_id) or {
                "bucket": "ignore", "group": item_id.removeprefix("demo-"),
                "reason": "Off the demo profile: nothing for any of the three projects."}
            self.buckets[item_id] = answer["bucket"]
            rows.append({"id": alias, **answer})

        def cited(entry: dict) -> Optional[dict]:
            ids = [aliases[i] for i in entry["source_item_ids"] if i in aliases]
            return {**entry, "source_item_ids": ids} if ids else None

        proposals = [p for p in map(cited, canned["proposals"]) if p is not None]
        urgent = [u for u in map(cited, canned["urgent"]) if u is not None]
        return json.dumps({"items": rows, "proposals": proposals, "urgent": urgent,
                           "pushes": []}, ensure_ascii=False)

    def _writeups(self, data: dict) -> str:
        """One write-up per source: its stored text and a source line, filed under the area of
        its demo topic; saves get a tentative reason."""
        rows = []
        for source in data["sources"]:
            item = self.store.get_item(source["id"]) if self.store else None
            topic = item.provenance.get("topic_tag") if item else None
            byline = source["author"] or source["url"]
            rows.append({
                "id": source["id"],
                "title": source["title"],
                "writeup": f"{(source['text'] or source['title']).strip()}\n\n"
                           f"- Source: {byline} ({source['published'] or 'undated'})",
                "why_saved": ("Probably kept as something to try in one of the three demo "
                              "projects." if source["deliberate"] else ""),
                "area": TOPIC_AREAS.get(topic, source["area_hint"]),
            })
        return json.dumps({"writeups": rows})

    @staticmethod
    def _filing(data: dict) -> str:
        """One topic page per area: an area with two or more new sources (or an existing page)
        gets ``<area>-reading-notes``; a lone source stays loose under its area."""
        titles = {area["key"]: area["title"] for area in data["areas"]}
        existing = {page["slug"] for page in data["pages"]}
        by_area: dict[str, list[dict]] = {}
        for source in data["batch"]:
            area = (source["areas"] or ["general"])[0]
            by_area.setdefault(area, []).append(source)
        assignments, new_pages, loose = [], [], []
        for area, sources in sorted(by_area.items()):
            slug = f"{area}-reading-notes"
            if slug not in existing and len(sources) < 2:
                loose += [{"source": s["source"], "area": area} for s in sources]
                continue
            if slug not in existing:
                new_pages.append({
                    "slug": slug,
                    "title": f"{titles[area]} reading notes",
                    "areas": [area],
                    "description": f"What the demo reader saved and followed about "
                                   f"{titles[area].lower()}.",
                })
            assignments += [{"source": s["source"], "page": slug,
                             "line": s["title"][:150].rstrip(".") + "."} for s in sources]
        return json.dumps({"assignments": assignments, "new_pages": new_pages, "loose": loose})

    @staticmethod
    def _summary(data: dict) -> str:
        """A linked list of the page's sources, newest first."""
        lines = [f"{data['title']}: {len(data['sources'])} source(s), newest first.", ""]
        lines += [f"- {source['title']} [[{source['slug']}]]" for source in data["sources"]]
        lines += ["", "**Open questions:** none recorded; the demo stand-in lists sources "
                      "where a real model summarises them."]
        return json.dumps({"summary": "\n".join(lines)})

    def _newsletter(self, prompt: str) -> str:
        """The daily brief: one numbered story per prompt row, in prompt order, with the item's
        summary and source link; stories published in the 24 hours before ``DEMO_NOW`` go under
        ``## New in the past 24 hours``, older ones under ``## Still relevant``."""
        sections: dict[str, list[str]] = {"## New in the past 24 hours": [],
                                          "## Still relevant": []}
        new, older = sections
        for match in _STORY_RE.finditer(prompt):
            item = self._item_by_url(match.group(2))
            if item is None:
                continue
            published = datetime.fromisoformat(match.group(1))
            stories = sections[new if DEMO_NOW - published <= timedelta(hours=24) else older]
            stories.append(f"{len(stories) + 1}. **{item.title.strip()}**\n\n"
                           f"   {' '.join((item.summary or item.title).split())}\n\n"
                           f"   Source: [original]({item.url})")
        return "\n\n".join(f"{heading}\n\n" + "\n\n".join(stories)
                           for heading, stories in sections.items() if stories)

    def _item_by_url(self, url: str) -> Optional[IntelItem]:
        if self.store is None:
            return None
        for item in self.store.list_items(limit=self.store.count_items()):
            if item.url == url:
                return item
        return None


class TelegramRecorder:
    """Stand-in for triage's Telegram topic sender: records each message, never sends."""

    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []

    def __call__(self, topic: str, markdown: str) -> None:
        self.messages.append((topic, markdown))

    def render(self) -> str:
        lines = ["# Wireline demo: Telegram alerts", "",
                 "Recorded by the demo's stand-in sender; nothing was sent.", ""]
        for topic, markdown in self.messages:
            lines += [f"## Topic: {topic}", "", markdown.strip(), ""]
        return "\n".join(lines).rstrip() + "\n"


def _no_delivery(*_args, **_kwargs) -> None:
    """Delivery stub: the brief step never posts anywhere."""


def _no_fetch(*_args, **_kwargs) -> None:
    """Article-fetch stub: the demo never reads the network."""


def _wiki_input(prompt: str) -> dict:
    """The JSON input of a wiki prompt (a retry appends text after it)."""
    payload = prompt.split(_INPUT_MARK, 1)[1].lstrip()
    return json.JSONDecoder().raw_decode(payload)[0]


# --- loading and output -------------------------------------------------------------------------


def load_items(path: Path) -> list[IntelItem]:
    """Map public-schema items onto ``IntelItem``: ``id`` doubles as ``native_id``, ``routes`` is
    ``route``; ``content_ref`` and ``context_refs`` have no internal field and go to provenance."""
    items = []
    for raw in json.loads(path.read_text(encoding="utf-8")):
        data = dict(raw)
        data["native_id"] = data["id"]
        if "routes" in data:
            data["route"] = data.pop("routes")
        provenance = dict(data.get("provenance") or {})
        for key in ("content_ref", "context_refs"):
            if data.get(key):
                provenance[key] = data.pop(key)
        data["provenance"] = provenance
        items.append(IntelItem.from_dict(data))
    return items


def prepare_out(out: Path) -> Path:
    """Return an absolute path to a newly created or existing empty output directory."""
    out = out.absolute()
    # Check before resolving: resolve() would hide a symlink and redirect the outputs.
    for path in (*reversed(out.parents), out):
        if path.is_symlink():
            raise SystemExit(f"demo: --out {out} uses a symlink ({path}); choose a real directory")
    out = out.resolve()
    try:
        out.mkdir(mode=0o700, parents=True)
    except FileExistsError:
        if not out.is_dir():
            raise SystemExit(f"demo: --out {out} exists and is not a directory") from None
        if any(out.iterdir()):
            raise SystemExit(f"demo: --out {out} is not empty; choose a new or empty directory") from None
    return out


def _ranked(items: list[IntelItem]) -> list[IntelItem]:
    return sorted(items, key=lambda it: (-float(it.scores.get("relevance_to_me", 0.0)), it.id))


def _brief_order(item: IntelItem) -> tuple:
    """Auto-reads by score, then judged picks in rank order, then deliberate saves by score."""
    chosen = item.provenance.get("selection")
    rank = chosen.get("rank", 0) if isinstance(chosen, dict) else 0
    return (item.source_kind in SAVE_KINDS, rank,
            -float(item.scores.get("relevance_to_me", 0.0)), item.id)


def render_briefs(store: ItemStore, briefed: list[IntelItem], model: StandInModel) -> str:
    lines = ["# Wireline demo: briefs", ""]
    for item in briefed:
        chosen = item.provenance.get("selection") or {}
        if item.source_kind in SAVE_KINDS:
            why = "deliberate save (always briefed)"
        elif chosen.get("admitted") == "auto-brief-floor":
            why = f"auto-read: scored at or above {float(chosen['floor']):g}, no model call"
        else:
            why = f"judged worth a read (rank {chosen['rank']}): {chosen['why']}"
        verdict = model.verdicts.get(item.id, {})
        reader = verdict.get("verdict", "-")
        if verdict.get("project"):
            reader += f" for `{verdict['project']}`"
        if verdict.get("lead"):
            reader += f": {verdict['lead']}"
        lines += [
            f"## {item.title}",
            "",
            f"- source: `{item.source_kind}` · {item.author or '-'} · <{item.url}>",
            f"- score: {float(item.scores.get('relevance_to_me', 0.0)):.1f}"
            f" · topic `{item.provenance.get('topic_tag', '-')}`",
            f"- why briefed: {why}",
            f"- reader verdict: {reader}",
            f"- triage: {model.buckets.get(item.id, 'not triaged').replace('_', ' ')}",
            "",
            (store.get_brief(item.id) or "").strip(),
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def render_digest(items: list[IntelItem]) -> str:
    messages = delivery.build_digest(_ranked(items), title="demo profile", threshold=DIGEST_SCORE)
    body = "\n\n---\n\n".join(messages) if messages else "(nothing cleared the digest threshold)"
    return f"# Wireline demo: digest\n\n{body}\n"


def _git(repo: Path, *argv: str) -> None:
    try:
        subprocess.run(["git", "-C", str(repo), *argv], check=True, capture_output=True,
                       text=True, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise SystemExit("demo: git is required to create the sample project repos") from None
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"demo: git {argv[0]} failed: {exc.stderr.strip()}") from None


def make_sample_projects(out: Path, model: StandInModel) -> tuple[Path, Path, dict]:
    """One-commit Git repos ``projects/<name>`` copied from ``examples/demo/projects``, indexed
    the way ``wireline.py setup`` indexes a checkout (local facts plus a model draft), and the
    project map and host config that point the pipeline at them (this machine only).
    Returns ``(projects_root, hosts_path, index)``."""
    root = out / "projects"
    root.mkdir()
    index: dict[str, dict] = {}
    for name in DEMO_PROJECTS:
        repo = root / name
        shutil.copytree(PROJECTS_SRC / name, repo)
        _git(repo, "init", "-q", "-b", "main")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", f"Sample {name} project for the Wireline demo")
        facts = project_index.local_facts(repo, now=DEMO_NOW)
        drafted, error = project_index.draft(name, repo, facts, model)
        if drafted is None:
            raise SystemExit(f"demo: indexing {name} failed: {error}")
        index[name] = project_index.entry(facts, fileable=True, drafted=drafted, now=DEMO_NOW)
    config = {name: project_index.routing_paragraph(record) for name, record in index.items()}
    config[project_index.SCAN_ROOTS_KEY] = [str(root)]
    config[project_index.INDEX_KEY] = index
    (out / "projects.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    # What `wireline.py setup` writes: no remote hosts, so every project is on this machine.
    hosts_path = out / "project-hosts.json"
    hosts_path.write_text(json.dumps({"hosts": {}, "canonical_hosts": {}, "excluded_repos": [],
                                      "directories": {}}, indent=2) + "\n", encoding="utf-8")
    return root, hosts_path, index


def query_mcp(db_path: Path, out: Path, projects_root: Path, hosts_path: Path) -> dict:
    """Ask the read-only MCP server what a coding agent would: items, projects, the filed
    proposals and wiki pages."""
    knowledge = mcp_server.IntelKnowledgeStore(
        db_path, read_only=True, projects_map=out / "projects.json",
        project_hosts=hosts_path, projects_root=projects_root,
    )
    try:
        return {
            "search_items": mcp_server.call_tool(knowledge, "search_items",
                                                 {"query": ITEMS_QUERY, "limit": 5}),
            "list_projects": mcp_server.call_tool(knowledge, "list_projects", {}),
            "list_proposals": mcp_server.call_tool(knowledge, "list_proposals", {}),
            "search_wiki": mcp_server.call_tool(knowledge, "search_wiki",
                                                {"query": WIKI_QUERY, "limit": 5}),
        }
    finally:
        knowledge.close()


def write_daily_brief(store: ItemStore, model: StandInModel, out: Path,
                      log: Callable[[str], object]) -> dict:
    """The daily brief over the stored briefs, persisted where the UI's Brief page reads it: the
    real selection, prompt, shape gate and persistence, with the stand-in writing the edition.
    Its ledger stays in memory, so nothing but the store changes."""
    # The prompt's operator context: the demo reader and the sample projects, not configs/.
    newsletter.DEFAULT_PROFILE = ABOUT_PATH
    newsletter.DEFAULT_PROJECTS = out / "projects.json"
    ledger = Path(":none:")
    result = newsletter.run_newsletter(
        store, title=BRIEF_TITLE, call=functools.partial(model, purpose="newsletter"),
        state_path=ledger, log=log,
    )
    blocks, picks = result["blocks"], result["picks"]
    if blocks:
        newsletter.finalize_newsletter(store, picks, blocks, title=BRIEF_TITLE,
                                       state_path=ledger, log=log)
    stories = sum(1 for block in blocks if re.match(r"\d+\. \*\*", block))
    return {"items": len(picks), "stories": stories,
            "error": result.get("error") or ("" if blocks else "no daily brief was written")}


def _open_entries(proposals: dict) -> list[tuple[str, str]]:
    """``(level, title)`` of each open entry of one ``list_proposals`` answer."""
    rows = []
    for level, entries in (proposals.get("open") or {}).items():
        for entry in entries:
            rows.append((level, str(entry.get("title") or entry.get("text") or "")))
    return rows


def run(out: Path, *, verbose: bool = False) -> dict:
    out = prepare_out(out)
    os.environ.update(_DEMO_ENV)
    os.environ.update(_GIT_ENV)
    os.environ["INTEL_STATE_DIR"] = str(out)
    # Targets and filing receipts read `<host>:<project>`: a fixed label keeps the hostname out.
    project_delivery.LOCAL_HOST = DEMO_HOST
    for hook in _LANE_WEBHOOK.values():
        os.environ.pop(hook, None)
    # The selection prompt reads its profile snippet from here.
    selection._PROFILE_PATH = ABOUT_PATH
    answers = json.loads(ANSWERS_PATH.read_text(encoding="utf-8"))
    model = StandInModel(None, answers)
    projects_root, hosts_path, index = make_sample_projects(out, model)
    os.environ["PROJECTS_MAP"] = str(out / "projects.json")
    os.environ["PROJECTS_DIR"] = str(projects_root)
    discovery = discover_project_targets(projects_root, hosts_path)
    if discovery.errors or sorted(t.name for t in discovery.targets) != sorted(DEMO_PROJECTS):
        raise SystemExit(f"demo: sample projects not discovered: {discovery.errors}")
    # The brief and selection prompts list routable projects through project_routing(), which
    # reads configs/project-hosts.json; point it at the sample projects instead.
    brief_engine.project_routing = lambda root=None: ProjectRouting(
        DEMO_PROJECTS, discovery.targets)
    project_map = brief_engine.load_project_map()
    db_path = out / DB_NAME
    db_path.touch(mode=0o600, exist_ok=False)
    log = (lambda line: print(line, file=sys.stderr)) if verbose else (lambda _line: None)
    telegram = TelegramRecorder()

    items = load_items(ITEMS_PATH)
    profile_text = ABOUT_PATH.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        previous_tempdir = tempfile.tempdir
        previous_sqlite_tmpdir = os.environ.get("SQLITE_TMPDIR")
        tempfile.tempdir = scratch
        os.environ["SQLITE_TMPDIR"] = scratch
        # Repo-write locks default to the system temp dir, fixed at import time.
        project_delivery._LOCK_ROOT = Path(scratch) / "project-delivery-locks"
        try:
            store = ItemStore(db_path)
            model.store = store
            try:
                for item in items:
                    store.upsert_item(item)
                scorer = ProfileScorer(client=StandInScorer(KeywordRules(profile_text)),
                                       profile_text=profile_text)
                scored = scorer.score_store(store, concurrency=1)
                counters = inbox_analysis.analyse_store(
                    store,
                    concurrency=1,
                    projects=list(DEMO_PROJECTS),
                    project_targets=list(discovery.targets),
                    post=_no_delivery,
                    oneshot=model,
                    fetch=_no_fetch,
                    log=log,
                )
                triaged = triage.run_triage(
                    store, FocusRegistry(), project_map,
                    configs=DEMO_DIR,
                    project_targets=list(discovery.targets),
                    push=telegram,
                    call=functools.partial(model, purpose="triage"),
                    log=log,
                )
                state = store.inbox_analysis_state()
                stored = store.list_items(limit=store.count_items())
                briefed = sorted((it for it in stored if it.id in state), key=_brief_order)
                saves = sum(1 for it in briefed if it.source_kind in SAVE_KINDS)
                auto_read = sum(1 for it in briefed if (it.provenance.get("selection") or {})
                                .get("admitted") == "auto-brief-floor")
                briefs_md = out / "briefs.md"
                digest_md = out / "digest.md"
                briefs_md.write_text(render_briefs(store, briefed, model), encoding="utf-8")
                digest_md.write_text(render_digest(stored), encoding="utf-8")
                # Write-ups file under the month an item was first seen; the demo's items were
                # "seen" on its fixed date, not on the real clock's (the steps above need now).
                with store._conn:
                    store._conn.execute("UPDATE items SET first_seen_at = ?",
                                        (DEMO_NOW.isoformat(),))
                wiki = wiki_update.run_update(
                    store,
                    wiki_update.Settings(root=out / "wiki", state_path=out / "wiki.json"),
                    registry=FocusRegistry(),
                    call=model,
                    today=DEMO_TODAY,
                    log=log,
                )
                # Before the store closes, so its close checkpoints the WAL and removes it.
                mcp_answers = query_mcp(db_path, out, projects_root, hosts_path)
                daily_brief = write_daily_brief(store, model, out, log)
            finally:
                store.close()
        finally:
            tempfile.tempdir = previous_tempdir
            if previous_sqlite_tmpdir is None:
                os.environ.pop("SQLITE_TMPDIR", None)
            else:
                os.environ["SQLITE_TMPDIR"] = previous_sqlite_tmpdir
    telegram_md = out / TELEGRAM_NAME
    telegram_md.write_text(telegram.render(), encoding="utf-8")
    mcp_json = out / "mcp.json"
    mcp_json.write_text(json.dumps(mcp_answers, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    # Per project: what was filed, alerted and written up, attributed by the reader's project.
    owner = {**answers["reader_projects"],
             **{i: p["project"] for p in answers["triage"]["proposals"]
                for i in p["source_item_ids"]}}
    writeups = json.loads((out / "wiki.json").read_text(encoding="utf-8")).get("writeups", {})
    per_project = {}
    lists = {entry["project"]: entry for entry in mcp_answers["list_proposals"]}
    for name in DEMO_PROJECTS:
        counts = lists[name].get("counts", {})
        per_project[name] = {
            "high": counts.get("high", 0),
            "medium": counts.get("medium", 0),
            "alerts": sum(1 for u in triaged["urgent"]
                          if any(owner.get(i) == name for i in u["item_ids"])),
            "wiki": sum(1 for item_id in writeups if owner.get(item_id) == name),
            "path": Path(lists[name].get("path") or projects_root / name / "docs" / "WIRELINE.md"),
            "entries": _open_entries(lists[name]),
            "index": index[name],
        }
    buckets = {b: sum(1 for v in model.buckets.values() if v == b) for b in triage.BUCKETS}
    return {
        "loaded": len(items),
        "from_x": sum(1 for it in items if it.source_kind.startswith("x_")),
        "kinds": sorted({it.source_kind for it in items}),
        "scored": scored,
        "auto_floor": inbox_analysis.auto_brief_floor(),
        "auto_read": auto_read,
        "judged": model.judged,
        "judged_picks": model.picks,
        "batches": model.calls.get("selection", 0),
        "saves": saves,
        "selected": auto_read + model.picks + saves,
        "briefed": counters["analysed"],
        "failed": counters["failed"],
        "reader_proposals": sum(1 for v in model.verdicts.values()
                                if v["verdict"] == "proposal"),
        "triage_status": triaged["status"],
        "triage_error": triaged["error"],
        "triaged": triaged["item_count"],
        "buckets": buckets,
        "proposals": len(triaged["proposals"]),
        "high": sum(1 for p in triaged["proposals"] if p["importance"] == "high"),
        "medium": sum(1 for p in triaged["proposals"] if p["importance"] == "medium"),
        "alerts": len(triaged["urgent"]),
        "alert_failures": triaged["urgent_failed"] + triaged["mirror_failed"],
        "telegram_messages": telegram.messages,
        "filed": triaged["automatic"],
        "filing_failed": triaged["automatic_failed"],
        "per_project": per_project,
        "writeups": len(wiki.writeups.written),
        "topic_pages": len(wiki.topics.pages_created),
        "wiki": out / "wiki",
        "wiki_failures": wiki.failures,
        "mcp_answers": mcp_answers,
        "projects_root": projects_root,
        "briefs": briefs_md,
        "digest": digest_md,
        "telegram": telegram_md,
        "mcp": mcp_json,
        "database": db_path,
        "daily_brief": daily_brief,
    }


def ui_env(out: Path) -> dict[str, str]:
    """The review UI's settings for a finished demo in ``out``: the demo's store, wiki, project
    map and sample repos, the UI's own database and editable files in ``out/ui``, and no address
    beside 127.0.0.1. Meant for the UI process's environment, which wins over every
    settings file."""
    out = out.resolve()
    ui = out / "ui"
    return {
        "WIRELINE_ROOT": str(REPO),
        "INTEL_SRC": str(REPO / "src"),
        "INTEL_DB": str(out / DB_NAME),
        "INTEL_STATE_DIR": str(out),
        "WIKI_DIR": str(out / "wiki"),
        "PROJECTS_MAP": str(out / "projects.json"),
        "CENTRE_PROJECTS_MAP": str(out / "projects.json"),
        "PROJECT_HOSTS_CONFIG": str(out / "project-hosts.json"),
        "PROJECTS_DIR": str(out / "projects"),
        "PROJECTS_ROOT": str(out / "projects"),
        "CENTRE_DB": str(ui / "centre.sqlite3"),
        "CENTRE_PROFILE_PATH": str(ui / "profile.md"),
        "CENTRE_SOURCES_CONFIG": str(ui / "sources.json"),
        "CENTRE_BIND_EXTRA": "",
        "CENTRE_EXTRA_UNITS": "",
        "CENTRE_DEMO": "1",
        "WIRELINE_HOST_LABEL": DEMO_HOST,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path(".wireline-demo"),
                        help="new or empty output directory; use a new directory for each run "
                             "(default: .wireline-demo)")
    parser.add_argument("--verbose", action="store_true", help="print the pipeline log to stderr")
    args = parser.parse_args(argv)
    s = run(args.out, verbose=args.verbose)
    answers = s["mcp_answers"]
    projects = s["per_project"]
    buckets = s["buckets"]
    print("Wireline demo: offline, stand-in model, nothing sent")
    print()
    print("0. Index your projects (this machine only)")
    for name, info in projects.items():
        record = info["index"]
        print(f"  {name}: {', '.join(record['stack'])}")
        print(f"    dependencies: {', '.join(record['dependencies']) or '-'}; "
              f"APIs: {', '.join(record['external_apis']) or '-'}")
    print("1. Collect")
    print(f"items loaded:   {s['loaded']} ({s['from_x']} from X; kinds: {', '.join(s['kinds'])})")
    print("2. Score and brief")
    print(f"items scored:   {s['scored']}")
    print(f"auto-read:      {s['auto_read']} scored {s['auto_floor']:g} or more (no model call)")
    batches = f"{s['batches']} batch" + ("" if s["batches"] == 1 else "es")
    print(f"judged:         {s['judged_picks']} of {s['judged']} below {s['auto_floor']:g} "
          f"worth a read ({batches})")
    print(f"saves:          {s['saves']} deliberate saves (always read)")
    print(f"selected:       {s['selected']}")
    print(f"briefed:        {s['briefed']} ({s['failed']} failed)")
    print(f"reader leads:   {s['reader_proposals']} proposal verdicts")
    print("3. Triage")
    print(f"triaged:        {s['triaged']} ({buckets['urgent']} urgent, "
          f"{buckets['proposal']} proposal, {buckets['worth_knowing']} worth knowing, "
          f"{buckets['ignore']} ignore)")
    print(f"proposals:      {s['proposals']} ({s['high']} high, {s['medium']} medium)")
    print("4. Telegram alerts (stand-in sender: recorded, never sent)")
    print(f"alerts:         {s['alerts']} urgent ({len(s['telegram_messages'])} messages, "
          f"{s['alert_failures']} failed)")
    for topic, text in s["telegram_messages"]:
        print(f"  ┌ topic {topic}")
        for line in text.strip().splitlines():
            print(f"  │ {line}")
        print("  └")
    print("5. File into your repos")
    print(f"filed:          {s['filed']} into docs/WIRELINE.md of {len(projects)} repos "
          f"({s['filing_failed']} failed)")
    print("6. Build the wiki")
    print(f"write ups:      {s['writeups']} in {s['wiki']}/sources")
    print(f"topic pages:    {s['topic_pages']} in {s['wiki']}/topics")
    print("7. Ask over MCP")
    items = answers["search_items"]
    print(f"search_items \"{ITEMS_QUERY}\": {len(items)} hit(s)")
    for hit in items:
        print(f"  - {hit.get('title')}")
    wiki_hits = answers["search_wiki"]
    print(f"search_wiki \"{WIKI_QUERY}\": {len(wiki_hits)} hit(s)"
          + (f", top: {wiki_hits[0]['path']}" if wiki_hits else ""))
    print(f"list_projects: {len(answers['list_projects'])} project(s) with stack, "
          "dependencies and APIs")
    print("list_proposals software-factory:")
    for level, title in projects["software-factory"]["entries"]:
        print(f"  [{level}] {title}")
    brief = s["daily_brief"]
    print("8. Write the daily brief")
    print(f"daily brief:    {brief['stories']} stories from {brief['items']} briefed feed items "
          "(saves stay out), stored for the UI's Brief page")
    print()
    print("Summary per project")
    for name, info in projects.items():
        print(f"{name + ':':18} proposals {info['high']} high, {info['medium']} medium; "
              f"Telegram alerts {info['alerts']}; wiki pages {info['wiki']}")
        print(f"{'':18} {info['path']}")
    print()
    print("Files")
    print(f"briefs:         {s['briefs']}")
    print(f"digest:         {s['digest']}")
    print(f"Telegram:       {s['telegram']}")
    print(f"MCP answers:    {s['mcp']}")
    print(f"projects:       {s['projects_root']}")
    print(f"database:       {s['database']}")
    if s["triage_status"] != "ok":
        print(f"triage failed: {s['triage_error']}", file=sys.stderr)
    for failure in s["wiki_failures"]:
        print(f"wiki step failed: {failure}", file=sys.stderr)
    if brief["error"]:
        print(f"daily brief failed: {brief['error']}", file=sys.stderr)
    failed = (s["failed"] or s["filing_failed"] or s["wiki_failures"] or s["alert_failures"]
              or s["triage_status"] != "ok" or brief["error"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
