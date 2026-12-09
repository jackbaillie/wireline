"""Focus: the operator's standing questions, area assignment, and the saves behind each area.

``configs/focus.json`` (gitignored; example ``configs/focus.example.json``) lists focus areas. Each
has stable ``key``, a title, an optional short ``label`` (a routed card's type, shown as the
``X · `` / ``SEO · `` prefix of its project-list title), a summary, the questions it is trying
to answer, and a deterministic ``match`` used wherever the brief engine did not assign the area
itself: an analysed source's model-assigned ``inbox_item_analyses.focus_areas``, otherwise its
scorer topic tag (``match.topic_tags``) or save tags (``match.save_tags``).

Each area page is a notebook of the operator's own saves (``focus_notebook``), matched by the same
rules. Reads only; the registry never changes stored data.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional
from urllib.parse import urlencode, urlsplit

from .schema import IntelItem, model_input_allowed
from .scorer import _normalize_topic_tag

if TYPE_CHECKING:
    from .store import ItemStore

_REPO_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
_KEY_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_AREA_FIELDS = frozenset({"key", "title", "label", "summary", "questions", "match"})
_LABEL_MAX = 12
_MATCH_FIELDS = ("topic_tags", "save_tags", "domains", "title_terms")
_SAVE_KINDS = frozenset({"x_bookmark", "youtube_save"})
_SOURCE_LABELS = {
    "x_following": "X following",
    "rss": "RSS",
    "hackernews": "Hacker News",
    "telegram": "Telegram",
    "github": "GitHub",
    "youtube": "YouTube",
}


@dataclass(frozen=True)
class FocusMatch:
    """Deterministic fallback signals for one area (all normalized at load)."""

    topic_tags: frozenset[str] = frozenset()
    save_tags: frozenset[str] = frozenset()
    domains: frozenset[str] = frozenset()
    title_terms: frozenset[str] = frozenset()


@dataclass(frozen=True)
class FocusArea:
    key: str
    title: str
    summary: str
    questions: tuple[str, ...]
    match: FocusMatch = field(default_factory=FocusMatch)
    label: str = ""  # short type shown before a routed card's title ("SEO · …"); "" for none


@dataclass(frozen=True)
class FocusRegistry:
    areas: tuple[FocusArea, ...] = ()

    @property
    def by_key(self) -> dict[str, FocusArea]:
        return {area.key: area for area in self.areas}

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(area.key for area in self.areas)


@dataclass(frozen=True)
class FocusEntry:
    """One notebook row: ``at`` is its first receipt or, for a kept non-save source, a later Keep;
    ``description`` is the opening of its stored brief/extraction, else of its own text."""

    id: str
    title: str
    url: str
    at: str
    origin: str
    link: str
    description: str = ""
    story_members: int = 0


@dataclass(frozen=True)
class FocusPage:
    """One page of an area's notebook section, and the section's full match count."""

    entries: tuple[FocusEntry, ...]
    total: int
    page: int
    pages: int


# --- registry ---------------------------------------------------------------------------------


def default_focus_path() -> Path:
    """``focus.json`` beside the project map (``PROJECTS_MAP`` or ``configs/projects.json``)."""
    projects_map = os.getenv("PROJECTS_MAP", "").strip()
    return (Path(projects_map).parent if projects_map else _REPO_CONFIGS) / "focus.json"


def load_focus_registry(path: Optional[Path] = None) -> FocusRegistry:
    """Load and validate the focus registry. Missing file → empty; anything invalid → ValueError."""
    config_path = Path(path) if path is not None else default_focus_path()
    try:
        text = config_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return FocusRegistry()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"{config_path}: unreadable focus registry: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{config_path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("areas"), list):
        raise ValueError(f"{config_path}: root must be an object with an `areas` list")
    unknown = sorted(k for k in data if k != "areas" and not str(k).startswith("_"))
    if unknown:
        raise ValueError(f"{config_path}: unknown root keys {unknown}")
    areas: list[FocusArea] = []
    seen: set[str] = set()
    for index, raw in enumerate(data["areas"], start=1):
        area = _parse_area(raw, f"{config_path}: area {index}")
        if area.key in seen:
            raise ValueError(f"{config_path}: duplicate area key {area.key!r}")
        seen.add(area.key)
        areas.append(area)
    return FocusRegistry(tuple(areas))


def _parse_area(raw: object, where: str) -> FocusArea:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: must be an object")
    unknown = sorted(set(raw) - _AREA_FIELDS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}")
    key = raw.get("key")
    if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
        raise ValueError(f"{where}: `key` must be a lowercase slug, got {key!r}")
    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{where} ({key}): `title` must be a non-blank string")
    label = raw.get("label", "")
    if "label" in raw and not (
        isinstance(label, str) and label.strip() and len(label.strip()) <= _LABEL_MAX
        and "\n" not in label and "\r" not in label
    ):
        raise ValueError(
            f"{where} ({key}): `label` must be a single-line string of 1-{_LABEL_MAX} characters"
        )
    summary = raw.get("summary", "")
    if not isinstance(summary, str):
        raise ValueError(f"{where} ({key}): `summary` must be a string")
    questions = _strings(raw.get("questions"), f"{where} ({key}): `questions`")
    if not questions:
        raise ValueError(f"{where} ({key}): `questions` must list at least one question")
    match_raw = raw.get("match", {})
    if not isinstance(match_raw, dict):
        raise ValueError(f"{where} ({key}): `match` must be an object")
    unknown = sorted(set(match_raw) - set(_MATCH_FIELDS))
    if unknown:
        raise ValueError(f"{where} ({key}): unknown match keys {unknown}")
    values = {
        name: _strings(match_raw.get(name, []), f"{where} ({key}): `match.{name}`")
        for name in _MATCH_FIELDS
    }
    match = FocusMatch(
        topic_tags=frozenset(filter(None, map(_normalize_topic_tag, values["topic_tags"]))),
        save_tags=frozenset(tag.lower() for tag in values["save_tags"]),
        domains=frozenset(domain.lower() for domain in values["domains"]),
        title_terms=frozenset(" ".join(term.casefold().split()) for term in values["title_terms"]),
    )
    return FocusArea(
        key=key,
        title=" ".join(title.split()),
        summary=" ".join(summary.split()),
        questions=tuple(" ".join(q.split()) for q in questions),
        match=match,
        label=" ".join(label.split()),
    )


def _strings(raw: object, where: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(v, str) and v.strip() for v in raw):
        raise ValueError(f"{where} must be a list of non-blank strings")
    return tuple(v.strip() for v in raw)


def parse_focus_areas(raw: object, registry: FocusRegistry) -> tuple[str, ...]:
    """Known keys from a model's ``focus_areas`` value, in order; anything else is dropped."""
    if not isinstance(raw, list):
        return ()
    known = set(registry.keys)
    keys: list[str] = []
    for value in raw:
        key = value.strip().lower() if isinstance(value, str) else ""
        if key in known and key not in keys:
            keys.append(key)
    return tuple(keys)


# --- assignment -------------------------------------------------------------------------------


def _title_matches(text: str, terms: frozenset[str]) -> bool:
    """At least one literal whole word/phrase; hyphens and whitespace separate phrase words."""
    if not terms:
        return True
    title = re.sub(r"[-\s]+", " ", text.casefold())
    return any(
        re.search(r"(?<!\w)" + re.escape(re.sub(r"[-\s]+", " ", term)) + r"(?!\w)", title)
        for term in terms
    )


def _match_rules(
    registry: FocusRegistry,
    *,
    topic_tag: object = "",
    save_tags: Iterable[str] = (),
    domain: str = "",
    text: str = "",
) -> tuple[str, ...]:
    tag = _normalize_topic_tag(topic_tag)
    saves = {str(t).lower() for t in save_tags}
    domain = (domain or "").strip().lower()
    return tuple(
        area.key
        for area in registry.areas
        if (
            (tag and tag in area.match.topic_tags)
            or (saves & area.match.save_tags)
            or (domain and domain in area.match.domains)
        )
        and _title_matches(text, area.match.title_terms)
    )


def assign_by_rules(
    item: Optional[IntelItem],
    registry: FocusRegistry,
    *,
    save_tags: Iterable[str] = (),
    domain: str = "",
) -> tuple[str, ...]:
    """Deterministic area keys, registry order: the item's topic tag, save tags or decision domain
    matched against each area's ``match`` lists."""
    if item is not None and not model_input_allowed(item.source, item.source_kind):
        return ()
    topic_tag = item.provenance.get("topic_tag") if item is not None else ""
    return _match_rules(
        registry,
        topic_tag=topic_tag,
        save_tags=save_tags,
        domain=domain,
        text=str(getattr(item, "title", "") or ""),
    )


def _known(keys: Iterable[str], registry: FocusRegistry) -> tuple[str, ...]:
    known = set(keys)
    return tuple(key for key in registry.keys if key in known)


def _stored_keys(raw: object) -> list[str]:
    try:
        values = json.loads(raw) if isinstance(raw, str) else []
    except json.JSONDecodeError:
        return []
    return [v for v in values if isinstance(v, str)] if isinstance(values, list) else []


def item_focus_areas(
    store: "ItemStore", item: IntelItem, registry: FocusRegistry
) -> tuple[str, ...]:
    """One item's areas: model-assigned when recorded, else the deterministic rules."""
    if not model_input_allowed(item.source, item.source_kind):
        return ()
    assigned = store.get_item_focus_areas(item.id)
    if assigned is not None:
        return _known(assigned, registry)
    return assign_by_rules(item, registry, save_tags=store.get_item_tags(item.id))


# --- saves ------------------------------------------------------------------------------------


def _parse_at(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _areas_of(registry: FocusRegistry) -> Callable[..., str]:
    """SQL callback: an item's area keys as a JSON list — its stored classification (including
    empty) when the brief engine recorded one, else the registry's deterministic rules."""
    def areas(topic, assigned, classified, title, tags) -> str:
        keys = (
            _known(_stored_keys(assigned), registry) if classified
            else _match_rules(
                registry, topic_tag=topic, save_tags=json.loads(tags or "[]"), text=title or ""
            )
        )
        return json.dumps(list(keys))

    return areas


NOTEBOOK_SECTIONS = ("saves",)
NOTEBOOK_PAGE_SIZE = 50
DESCRIPTION_CHARS = 300
_SEARCH_WORDS = 8
_SAVE_ORIGINS = {
    "x_bookmark": "X bookmark",
    "youtube_save": "YouTube playlist save",
}
_HEADING = re.compile(r"^\s{0,3}#{1,6}(\s|$)")
_RULE = re.compile(r"^\s*([-*_=])(\s*\1){2,}\s*$")
_LINE_LEAD = re.compile(r"^(?:[>*+\-]\s+|\d+[.)]\s+)+")
_LABEL_LEAD = re.compile(r"^\*\*[^*]{1,40}\*\*\s*[:—–-]?\s*")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def describe(text: str, *, limit: int = DESCRIPTION_CHARS) -> str:
    """What a source is, from the opening of its write-up: the first prose paragraph, skipping
    headings, fences and rules, without markdown marks; its first one or two sentences within
    ``limit`` characters (one long sentence is cut at a word, with an ellipsis)."""
    lines: list[str] = []
    fenced = False
    for raw in (text or "").splitlines():
        line = raw.strip()
        if line.startswith(("```", "~~~")):
            fenced = not fenced
        elif not fenced and line and not _HEADING.match(raw) and not _RULE.match(line) \
                and not line.startswith("|"):
            lines.append(_LABEL_LEAD.sub("", _LINE_LEAD.sub("", line)))
            continue
        if lines:
            break
    prose = " ".join(
        _MD_LINK.sub(r"\1", " ".join(lines)).replace("**", "").replace("__", "").replace("`", "")
        .split()
    )
    if not prose:
        return ""
    sentences = _SENTENCE_END.split(prose)
    first = sentences[0]
    if len(first) > limit:
        return first[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:—– ") + "…"
    pair = " ".join(sentences[:2])
    return pair if len(pair) <= limit else first


def _notebook_entry(row: Mapping[str, Any], labels: Mapping[str, str]) -> FocusEntry:
    kept = row["reference_at"] is not None
    kind = str(row["source_kind"] or "")
    if kind in _SAVE_ORIGINS:
        origin = _SAVE_ORIGINS[kind]
    else:
        origin = f"Kept · {_source_origin(row, labels)}"
    title = str(row["title"] or "")
    description = describe(str(row["brief_head"] or "")) or describe(str(row["text_head"] or ""))
    return FocusEntry(
        id=row["id"], title=title, url=str(row["url"] or ""), at=str(row["at"] or ""),
        origin=origin,
        link=_library_link(kind="kept" if kept else "all", sel=f"source:item:{row['id']}",
                           view="detail"),
        description="" if description.casefold() == title.strip().casefold() else description,
        story_members=int(row.get("story_members") or 0),
    )


def focus_notebook(
    store: "ItemStore",
    registry: FocusRegistry,
    key: str,
    section: str,
    *,
    query: str = "",
    page: int = 1,
    per_page: int = NOTEBOOK_PAGE_SIZE,
) -> FocusPage:
    """One page of an area's notebook, newest first: ``saves`` (deliberate-save lanes and kept
    references). ``query`` words must all appear in the title or the stored brief/extraction. A
    page past the end shows the last page."""
    if key not in registry.by_key:
        raise ValueError(f"unknown Focus area: {key}")
    if section not in NOTEBOOK_SECTIONS:
        raise ValueError(f"unknown Focus notebook section: {section}")
    words = list(dict.fromkeys(query.lower().split()))[:_SEARCH_WORDS]
    page = max(1, page)
    areas = _areas_of(registry)
    total, rows = store.focus_notebook_rows(
        areas, section=section, area=key, words=words, limit=per_page, offset=(page - 1) * per_page
    )
    pages = max(1, -(-total // per_page))
    if not rows and page > pages:
        page = pages
        total, rows = store.focus_notebook_rows(
            areas, section=section, area=key, words=words, limit=per_page,
            offset=(page - 1) * per_page,
        )
    labels = _x_list_labels() if any(row["source_kind"] == "x_list" for row in rows) else {}
    return FocusPage(
        entries=tuple(_notebook_entry(row, labels) for row in rows),
        total=total, page=page, pages=pages,
    )


def focus_notebook_counts(store: "ItemStore", registry: FocusRegistry) -> dict[str, Any]:
    """Every area's ``saves`` count, and ``unsorted``: saves in no area."""
    areas = _areas_of(registry)
    counts: dict[str, Any] = {"unsorted": 0}
    for section in NOTEBOOK_SECTIONS:
        per_area = dict.fromkeys(registry.keys, 0)
        for assigned, n in store.focus_notebook_counts(areas, section=section).items():
            keys = json.loads(assigned)
            if not keys and section == "saves":
                counts["unsorted"] += n
            for area in keys:
                per_area[area] += n
        counts[section] = per_area
    return counts


# --- display helpers --------------------------------------------------------------------------


def _x_list_labels() -> dict[str, str]:
    from .collections_tag import source_labels_from_x_list_specs  # imports brief_engine

    return source_labels_from_x_list_specs(os.getenv("X_LIST_IDS", ""))


def _source_origin(row: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    source_kind = str(row.get("source_kind") or "")
    if source_kind in _SAVE_KINDS:
        return "saved by me"
    if source_kind == "x_list":
        label = labels.get(str(row.get("source") or ""), "")
        return f"x-list: {label}" if label else "x-list"
    return _SOURCE_LABELS.get(source_kind, source_kind.replace("_", " "))


def focus_source_line(sources: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The top line of a Focus card: where its sources came from, then one link per source,
    named by its author (an X @handle), else its title, else its site.

    ``sources`` are ``ItemStore`` Focus source rows.
    """
    rows = list(sources)
    labels = _x_list_labels() if any(s.get("source_kind") == "x_list" for s in rows) else {}
    origins: list[str] = []
    links: dict[str, str] = {}
    for source in rows:
        kind = str(source.get("source_kind") or "")
        if source.get("is_save"):
            origins.append("From your saves")
        elif kind == "x_list":
            label = labels.get(str(source.get("source") or ""), "")
            origins.append(f"X list · {label}" if label else "X list")
        else:
            origins.append(_SOURCE_LABELS.get(kind, kind.replace("_", " ")))
        url = str(source.get("url") or "")
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            continue
        text = str(source.get("author") or source.get("title") or "") or parts.netloc
        links.setdefault(text, url)
    return {
        "origin": ", ".join(dict.fromkeys(o for o in origins if o)),
        "links": [{"text": text, "url": url} for text, url in links.items()],
    }


def _library_link(**params: str) -> str:
    return "/library?" + urlencode(params)

