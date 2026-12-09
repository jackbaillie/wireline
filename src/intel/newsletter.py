"""Per-run daily newsletter — one model turn synthesizes persisted briefs into an edition.

With ``NEWSLETTER_FROM_BRIEFS=1``, the newsletter consumes briefs created since the last
ledgered edition. Ordinary briefed items are recency-ranked and capped. Deliberate saves (X
bookmarks, YouTube playlist saves) are EXCLUDED entirely unless ``include_saves=True``
(``NEWSLETTER_INCLUDE_SAVES=1``; default off: a save is already a deliberate act, so it does not
need re-serving in a daily newsletter) — they stay scored, briefed, in the Library and in the MCP,
and they stay OUT of the newsletter ledger, so flipping the knob on later still finds them eligible
rather than silently consumed. With the knob on they ride in a separate final ``## Saved by you``
section exactly as before. With the knob off (the default), the floor-gated condensed-item selector
picks the edition and applies the same save exclusion. Both paths collapse within-run
near-duplicate story titles.

``run_newsletter`` only selects/synthesizes/shape-gates + an optional Discord post; the caller fans
``blocks`` out to email/Telegram and calls ``finalize_newsletter`` to persist the centre copy, mark
the ledger, and stamp selected items delivered — but only after a delivery attempt succeeds.
"""
from __future__ import annotations

import functools
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import llm_backend, paths
from .brief_engine import (
    DEFAULT_PROJECTS_MAP,
    SAVE_KINDS,
    load_project_map,
    load_state,
    save_state,
)
from .schema import IntelItem, model_input_allowed
from .store import ItemStore
from .voice import HOUSE_VOICE

STATE_FILE = "newsletter.json"  # in the state directory
DEFAULT_PROFILE = Path(__file__).resolve().parents[2] / "configs" / "profile.md"
DEFAULT_PROJECTS = DEFAULT_PROJECTS_MAP
_PROFILE_CLIP = 32_000  # the full profile doc; the bound only guards against runaway growth
_PROJECTS_CLIP = 3000
_BRIEF_MATERIAL_CLIP = 600
_TITLE_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in",
    "is", "it", "its", "of", "on", "or", "post", "rt", "that", "the", "this", "to", "tweet",
    "via", "was", "were", "will", "with",
})
_SAVE_ORIGINS = {
    "x_bookmark": "X bookmark",
    "youtube_save": "YouTube playlist save",
}

_NEWSLETTER_SYSTEM = (
    "Write a clear personal intelligence newsletter from the supplied items. Identify unfamiliar "
    "tools and protocols briefly, report the concrete development, and connect it to the supplied "
    "interests or projects when there is a specific useful fit. Combine duplicate stories and omit "
    "low-signal items. No first-person narrator, dramatic setup or generic lessons.\n\n"
    "Use these sections, in this order, and no others:\n"
    "## New in the past 24 hours\n"
    "- Number each story (`1.`, `2.`, ...). Start every story with a bold, one-line headline: "
    "`1. **Specific headline**`.\n"
    "- Follow with a short paragraph: name and what it is, the concrete development or result, "
    "then an optional specific use for an interest or project in OPERATOR CONTEXT. Include target, "
    "protocol and chain where supplied and useful; never guess missing details. Suggestions such "
    "as 'could be worth reviewing for <project>' are welcome when the paragraph explains what could "
    "be useful. Do not force a project connection or append benchmark commentary to every item. "
    "Keep relevance within the paragraph, not a separate 'Why you care' or 'Why it matters' line.\n"
    "- End the story with its source link on a separate line, using the supplied URL verbatim, for "
    "example `Source: [original](url)`. If one story combines multiple supplied items, include each "
    "source link.\n\n"
    "## Still relevant\n"
    "- Use exactly the same numbered-story shape for older-but-actionable developments. Decide which "
    "section a story belongs in from its published timestamp, falling back to captured timestamp. "
    "Do not treat an old item as new merely because it was captured recently.\n\n"
    "## Worth acting on today\n"
    "- Include only concrete review or monitoring suggestions supported by the stories and "
    "OPERATOR CONTEXT. Omit this section if the useful suggestions are already in the story "
    "paragraphs; no duplicate action list. Suggestions are not approved tasks, execution "
    "instructions or trade recommendations.\n\n"
    "EDITORIAL RULES:\n"
    "- NO PADDING. If a usual topic area has nothing important, say nothing about it. Never pad a "
    "thin day; fewer, meatier stories are better than broad coverage.\n"
    "- Drop any empty section rather than printing a heading with filler beneath it.\n"
    "- If an item is the SAME STORY as one already covered in a recent brief (see ALREADY COVERED, "
    "when present), omit it entirely, even from a different source or under a reworded headline.\n"
    "- Story facts come only from supplied material. Operator context explains potential relevance, "
    "not story facts, current project implementation or approval. Never invent a number, name, "
    "claim, project dependency or task.\n"
    "- Keep section headers at `## ` level because downstream views split on them. Markdown only. "
    "Do NOT include JSON, a proposal block, a title above the sections, a preamble, or commentary "
    "about this task."
)


def _rel(item: IntelItem) -> float:
    return float(item.scores.get("relevance_to_me", item.scores.get("relevance", 0.0)) or 0.0)


def _age_days(item: IntelItem, *, now: Optional[datetime] = None) -> float:
    """Age in days since ``item.captured_at``, at ``now`` (default: current UTC instant).

    ``captured_at`` is normally an already-parsed aware ``datetime`` (see ``schema.IntelItem``), but
    this tolerates a raw ISO string too; naive values are assumed UTC. Missing/unparseable ->
    age 0 (no recency penalty) rather than raising — a synthesis run must never crash on bad
    timing data."""
    now = now or datetime.now(timezone.utc)
    raw = getattr(item, "captured_at", None)
    if isinstance(raw, str):
        try:
            raw = datetime.fromisoformat(raw)
        except ValueError:
            return 0.0
    if not isinstance(raw, datetime):
        return 0.0
    if raw.tzinfo is None:
        raw = raw.replace(tzinfo=timezone.utc)
    return max((now - raw).total_seconds() / 86400.0, 0.0)


def _decayed_score(item: IntelItem, *, half_life_days: float, now: Optional[datetime] = None) -> float:
    """Ordering score: raw relevance decayed by age, so stale re-scored items can't outrank today's
    news purely on relevance (a batch of old bookmarks re-scored high would otherwise crowd out the
    day's actual items). ``half_life_days <= 0`` disables decay (pure-relevance order). This is an
    ORDERING signal only — the floor check in ``select_for_newsletter`` stays on raw, undecayed
    relevance."""
    rel = _rel(item)
    if half_life_days <= 0:
        return rel
    return rel * (0.5 ** (_age_days(item, now=now) / half_life_days))


def _title_key(title: str) -> str:
    """An exact-title dedup slug, or "" when a headline is too generic to be a reliable story id.
    Only distinctive headlines (at least four tokens) participate; normalized Jaccard matching below
    handles reworded titles within a run."""
    slug = re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")
    return slug if slug.count("-") >= 3 else ""


def _title_tokens(title: str) -> frozenset[str]:
    """Distinctive title tokens for mechanical within-run story matching."""
    without_handles = re.sub(r"@[A-Za-z0-9_]+", " ", title or "")
    return frozenset(
        token for token in re.findall(r"[a-z0-9]+", without_handles.lower())
        if token not in _TITLE_STOPWORDS
    )


def _near_duplicate(tokens: frozenset[str], seen: Iterable[frozenset[str]]) -> bool:
    if not tokens:
        return False
    for other in seen:
        union = tokens | other
        if union and len(tokens & other) / len(union) >= 0.6:
            return True
    return False


def _deduplicate_sorted(
    items: Iterable[IntelItem],
    state: dict,
    *,
    dedup_days: float,
    cap: int,
    seed_items: Iterable[IntelItem] = (),
) -> list[IntelItem]:
    """Deduplicate score-sorted items, retaining the first (therefore highest-ranked) story."""
    seeds = list(seed_items)
    seen_keys = {_title_key(t) for t in _recent_titles(state, days=dedup_days)}
    seen_keys.update(key for key in (_title_key(it.title) for it in seeds) if key)
    seen_tokens = [tokens for tokens in (_title_tokens(it.title) for it in seeds) if tokens]
    out: list[IntelItem] = []
    for it in items:
        key = _title_key(it.title)
        tokens = _title_tokens(it.title)
        if (key and key in seen_keys) or _near_duplicate(tokens, seen_tokens):
            continue
        if key:
            seen_keys.add(key)
        if tokens:
            seen_tokens.append(tokens)
        out.append(it)
        if len(out) >= cap:
            break
    return out


def _recent_titles(
    state: dict, *, days: float, cap: int = 80, store: Optional[ItemStore] = None,
) -> list[str]:
    """Titles newslettered within ``days``, most-recent first (capped). Ledger entries without a
    title simply don't constrain dedup."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    dated: list[tuple[datetime, str, str]] = []
    for item_id, v in state.items():
        if not isinstance(v, dict):
            continue
        title, at = (v.get("title") or "").strip(), v.get("at")
        if not title or not at:
            continue
        try:
            when = datetime.fromisoformat(at)
        except ValueError:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if when >= cutoff:
            dated.append((when, item_id, title))
    dated.sort(key=lambda p: p[0], reverse=True)
    if store is None:
        return [title for _, _, title in dated[:cap]]
    return [
        it.title
        for it in store.get_items_batch((item_id for _, item_id, _ in dated[:cap]), for_model=True)
    ]


_LINK_IN_MARKDOWN = re.compile(r"\[[^\]]+\]\(https?://[^)\s]+\)")

def looks_like_newsletter(text: str) -> bool:
    """Positive shape gate for the editorial synthesis output.

    A real brief has an editorial section, a numbered bold headline, and a source link.
    Relevance belongs in the prose, not a mandatory labelled line. These structural markers keep
    agent errors and stray category bullets away from delivery without pinning editorial wording.
    """
    t = (text or "").strip()
    lines = [ln for ln in t.splitlines() if ln.strip()]
    has_section = any(
        ln.strip() in ("## New in the past 24 hours", "## Still relevant", "## Saved by you")
        for ln in lines
    )
    has_story = any(re.match(r"^\d+\.\s+\*\*[^*]+\*\*\s*$", ln.strip()) for ln in lines)
    has_source = bool(_LINK_IN_MARKDOWN.search(t))
    return has_section and has_story and has_source


def select_for_newsletter(items: Iterable[IntelItem], state: dict, *, floor: float, cap: int,
                          dedup_days: float = 10.0,
                          recency_half_life_days: float = 7.0,
                          include_saves: bool = False) -> list[IntelItem]:
    # ``include_saves=False`` (NEWSLETTER_INCLUDE_SAVES=0 default) drops EVERY deliberate save,
    # one rung broader: a save is already a deliberate act, so re-serving it in the
    # daily digest is noise. The condensed-item path and the briefs path
    # (NEWSLETTER_FROM_BRIEFS=1) must never disagree on this.
    eligible = [it for it in items
                if it.id not in state and _rel(it) >= floor
                and model_input_allowed(it.source, it.source_kind)
                and (include_saves or it.source_kind not in SAVE_KINDS)]
    # Recency-decayed ORDER only — eligibility above stays on raw relevance so a
    # quiet run still surfaces an old-but-eligible item; only where it lands (and therefore what a
    # full cap or a title-dedup collision keeps) is decayed.
    now = datetime.now(timezone.utc)
    eligible.sort(key=lambda it: _decayed_score(it, half_life_days=recency_half_life_days, now=now),
                  reverse=True)
    # Exact-title matches suppress recently covered stories; within the score-sorted current run,
    # normalized-token Jaccard matching also catches reworded reposts. Running dedup after the decay
    # sort means the highest decayed-score member of each ordinary duplicate group wins.
    return _deduplicate_sorted(
        eligible, state, dedup_days=dedup_days, cap=cap,
    )


def _parse_timestamp(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _last_edition_at(state: dict) -> Optional[datetime]:
    stamps = [
        parsed
        for entry in state.values()
        if isinstance(entry, dict)
        for parsed in [_parse_timestamp(entry.get("at"))]
        if parsed is not None
    ]
    return max(stamps, default=None)


def select_briefed_for_newsletter(
    store: ItemStore,
    state: dict,
    *,
    cap: int,
    dedup_days: float = 10.0,
    recency_half_life_days: float = 7.0,
    include_saves: bool = False,
) -> tuple[list[IntelItem], list[IntelItem], dict[str, Optional[str]]]:
    """Return capped ordinary picks, deliberate saves, and their persisted brief text.

    ``include_saves=False`` (NEWSLETTER_INCLUDE_SAVES=0 default) returns NO
    saves: a save-kind item is skipped before it can reach ``ordinary``, so it never enters ``picks``
    and therefore never gets ledgered ``newslettered`` by ``finalize_newsletter`` — turning the knob
    back on leaves it eligible instead of silently consumed. An empty ``saves`` also means ordinary
    stories are no longer deduped against saves that aren't in the edition (``seed_items`` below).
    With the knob on, saves are uncapped and always included, as they were before."""
    cutoff = _last_edition_at(state)
    ordinary: list[IntelItem] = []
    saves: list[IntelItem] = []
    for row in store.list_briefs(limit=4000, for_model=True):
        item_id = row.get("item_id")
        if not item_id or item_id in state:
            continue
        created_at = _parse_timestamp(row.get("created_at"))
        if cutoff is not None and (created_at is None or created_at <= cutoff):
            continue
        item = store.get_item(item_id)
        if item is None or not model_input_allowed(item.source, item.source_kind):
            continue
        if item.source_kind in SAVE_KINDS:
            if include_saves:
                saves.append(item)
        else:
            ordinary.append(item)

    now = datetime.now(timezone.utc)
    def score_key(item: IntelItem) -> float:
        return _decayed_score(
            item, half_life_days=recency_half_life_days, now=now,
        )
    ordinary.sort(key=score_key, reverse=True)
    saves.sort(key=score_key, reverse=True)
    ordinary = _deduplicate_sorted(
        ordinary, state, dedup_days=dedup_days, cap=cap, seed_items=saves,
    )
    picks = ordinary + saves
    briefs = {item.id: store.get_brief(item.id) for item in picks}
    return ordinary, saves, briefs


def _format_item_date(value: object) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat(timespec="seconds")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "unknown"


def _material(item: IntelItem, *, limit: int = 1200) -> str:
    body = (item.enrichment.get("condensed") or item.provenance.get("relevance_reason")
            or item.summary or item.text or "").replace("\r", " ").strip()
    if len(body) > limit:
        body = body[:limit].rsplit(" ", 1)[0] + "…"
    title = (item.title or "(untitled)").replace("\n", " ").strip()
    return (
        f"- [{_rel(item):.0f}] {item.source_kind} · {title}\n"
        f"  published: {_format_item_date(getattr(item, 'published_at', None))}\n"
        f"  captured: {_format_item_date(getattr(item, 'captured_at', None))}\n"
        f"  material: {body}\n"
        f"  link: {item.url}"
    )


def _clip_at_word(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    boundary = clipped.rfind(" ")
    if boundary > 0:
        clipped = clipped[:boundary]
    return clipped.rstrip() + "…"


def _brief_material(item: IntelItem, brief: Optional[str], *, origin: str = "") -> str:
    """Newsletter prompt material from a persisted brief, falling back to the condensed item."""
    if not brief or not brief.strip():
        fallback = _material(item)
        if not origin:
            return fallback
        return fallback.replace(
            f"] {item.source_kind} ·", f"] saved origin: {origin} ·", 1,
        )
    body = _clip_at_word(brief.replace("\r", " ").strip(), _BRIEF_MATERIAL_CLIP)
    title = (item.title or "(untitled)").replace("\n", " ").strip()
    source = f"saved origin: {origin}" if origin else item.source_kind
    return (
        f"- [{_rel(item):.0f}] {source} · {title}\n"
        f"  published: {_format_item_date(getattr(item, 'published_at', None))}\n"
        f"  captured: {_format_item_date(getattr(item, 'captured_at', None))}\n"
        f"  material: {body}\n"
        f"  link: {item.url}"
    )


def _operator_context() -> str:
    """Load runtime-only interests and a compact active-project digest; missing files are normal."""
    try:
        profile = DEFAULT_PROFILE.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        profile = ""
    if len(profile) > _PROFILE_CLIP:
        profile = profile[:_PROFILE_CLIP].rsplit(" ", 1)[0] + "…"

    projects = load_project_map(DEFAULT_PROJECTS)
    project_lines = [f"- {name}: {desc[:240]}" for name, desc in sorted(projects.items())]
    project_text = "\n".join(project_lines)
    if len(project_text) > _PROJECTS_CLIP:
        project_text = project_text[:_PROJECTS_CLIP].rsplit("\n", 1)[0] + "\n- …"

    parts: list[str] = []
    if profile:
        parts.append(f"Interests and working preferences:\n{profile}")
    if project_text:
        parts.append(f"Active projects:\n{project_text}")
    if not parts:
        return ""
    return (
        "\n\nOPERATOR CONTEXT — use only to select stories and explain specific potential uses "
        "within their paragraphs; not evidence for story facts or permission to execute tasks:\n"
        + "\n\n".join(parts)
    )


def build_newsletter_prompt(
    items: list[IntelItem],
    recent_titles: Iterable[str] = (),
    *,
    briefs: Optional[dict[str, Optional[str]]] = None,
    saved_items: Iterable[IntelItem] = (),
) -> str:
    saved = list(saved_items)
    if any(not model_input_allowed(it.source, it.source_kind) for group in (items, saved) for it in group):
        raise ValueError("source is not eligible for model input")
    if briefs is None:
        rows = "\n".join(_material(it) for it in items)
    else:
        rows = "\n".join(_brief_material(it, briefs.get(it.id)) for it in items)
    saved_rows = ""
    system = _NEWSLETTER_SYSTEM
    if saved:
        system = system.replace(
            "Use these sections, in this order, and no others:",
            "Use these ordinary sections in this order, followed by the required saved section:",
        )
        system += (
            "\n\nAfter all ordinary sections, add `## Saved by you`. Include every item under "
            "`Deliberate saves` below, clearly labelled in its bold numbered headline as "
            "`X bookmark` or `YouTube playlist save` according to its supplied origin. "
            "Distil each saved brief into a short paragraph identifying the subject, the useful "
            "finding and any supported connection to the supplied interests or projects; end with "
            "its source link. Never move a deliberate save into an ordinary section or omit it."
        )
        saved_rows = "\n\nDeliberate saves (all required):\n\n" + "\n".join(
            _brief_material(
                it,
                briefs.get(it.id) if briefs is not None else None,
                origin=_SAVE_ORIGINS[it.source_kind],
            )
            for it in saved
        )
    titles = [t for t in recent_titles if t]
    covered = ""
    if titles:
        lines = "\n".join(f"- {t}" for t in titles)
        covered = ("\n\nALREADY COVERED in recent briefs — do NOT include any item above that is the "
                   "SAME STORY as one of these, even from a different source or a reworded headline:\n"
                   f"{lines}")
    context = _operator_context()
    return f"{system}{context}\n\n{HOUSE_VOICE}\n\nItems for today's newsletter:\n\n{rows}{saved_rows}{covered}"


def default_state_path() -> Path:
    return paths.state_dir() / STATE_FILE


def _load(state_path) -> dict:
    state_path = default_state_path() if state_path is None else state_path
    return {} if str(state_path) == ":none:" else load_state(state_path)


def _save(state: dict, state_path) -> None:
    state_path = default_state_path() if state_path is None else state_path
    if str(state_path) != ":none:":
        save_state(state, state_path)


def mark_existing_backlog(store: ItemStore, *, floor: float = 6.0, state_path: Optional[Path] = None) -> int:
    """One-time: mark currently-eligible items as backlog so only NEW items get newslettered."""
    state = _load(state_path)
    n = 0
    for it in store.list_items(limit=4000, for_model=True):
        if it.id not in state and _rel(it) >= floor:
            state[it.id] = {"status": "backlog"}
            n += 1
    # ALWAYS persist (even n=0): the runner uses the state file's existence as "already seeded" —
    # a conditional save would leave a cold store re-seeding forever and swallowing its first real
    # batch.
    _save(state, state_path)
    return n


def run_newsletter(
    store: ItemStore, *,
    floor: float = 6.0, cap: int = 30, min_items: int = 2,
    webhook_url: Optional[str] = None, title: str = "",
    post: Optional[Callable] = None,
    call: Callable[..., tuple[bool, str, str]] = functools.partial(
        llm_backend.complete, purpose="newsletter"
    ),
    state_path: Optional[Path] = None,
    log: Callable[[str], object] = print, _state: Optional[dict] = None,
    dedup_days: float = 10.0, recency_half_life_days: float = 7.0,
    include_saves: bool = False,
) -> dict:
    """Select -> synthesize (one model turn) -> shape-gate -> optional Discord post.

    Deliberately STOPS SHORT of persisting/marking: marking the ledger before the
    email/Telegram fanout meant a run where every send failed still ledgered the brief, so it
    silently never retried. This returns ``picks``/``blocks``/``discord_sent`` so the caller can fan
    the SAME synthesized brief out to every delivery surface and, only once at least one surface
    actually delivered (or none is configured at all), call ``finalize_newsletter`` to persist the
    centre copy, mark the ledger, and stamp the picked items ``delivered``.

    ``webhook_url=None`` skips the Discord post but
    still synthesizes and returns ``blocks``/``picks`` for the caller's email/Telegram fanout.
    Discord is one optional delivery surface, not the gate on the newsletter existing.
    """
    from .delivery import build_embed_document, post_to_discord
    post = post or post_to_discord
    state = _state if _state is not None else _load(state_path)
    from_briefs = os.getenv("NEWSLETTER_FROM_BRIEFS", "0") == "1"
    if from_briefs:
        ordinary, saves, briefs = select_briefed_for_newsletter(
            store, state, cap=cap, dedup_days=dedup_days,
            recency_half_life_days=recency_half_life_days,
            include_saves=include_saves,
        )
        picks = ordinary + saves
        prompt = build_newsletter_prompt(
            ordinary, recent_titles=_recent_titles(state, days=dedup_days, store=store),
            briefs=briefs, saved_items=saves,
        )
    else:
        picks = select_for_newsletter(
            store.list_items(limit=4000, for_model=True), state, floor=floor, cap=cap,
            dedup_days=dedup_days, recency_half_life_days=recency_half_life_days,
            include_saves=include_saves,
        )
        prompt = build_newsletter_prompt(
            picks, recent_titles=_recent_titles(state, days=dedup_days, store=store),
        )
    if len(picks) < min_items:
        log(f"[newsletter] only {len(picks)} eligible (<{min_items}); skipping")
        return {"posted": 0, "items": len(picks), "blocks": [], "picks": picks, "discord_sent": 0}
    ok, out, err = call(prompt)
    if not ok or not out.strip():
        log(f"[newsletter] synthesis failed: {err}")             # unmarked -> retried next run
        return {"posted": 0, "items": len(picks), "blocks": [], "picks": picks, "error": err,
                "discord_sent": 0}
    if not looks_like_newsletter(out):
        err = f"synthesis output failed the shape gate (len {len(out.strip())}): {out.strip()[:160]}"
        log(f"[newsletter] {err}")                              # unmarked -> retried next run
        return {"posted": 0, "items": len(picks), "blocks": [], "picks": picks, "error": err,
                "discord_sent": 0}
    header = (f"🧠 {title}".strip()) if title else "🧠 Daily Brief"
    blocks = [b for b in out.strip().split("\n\n") if b.strip()]
    # `blocks` + `picks` are returned so the caller can fan the SAME synthesized brief out to email +
    # Telegram, and finalize, without a second model call. Discord posting stays failure-gated here;
    # email/Telegram/finalize happen entirely in the caller (scripts/inbox_analyze.py).
    result = {"posted": 0, "items": len(picks), "blocks": blocks, "picks": picks, "discord_sent": 0}
    sent = 0
    if webhook_url:
        for msg in build_embed_document(blocks, header=header):
            try:
                post(webhook_url, msg["content"], embeds=msg["embeds"])
                sent += 1
            except Exception as exc:
                log(f"[newsletter] post failed: {exc!r}")        # partial -> caller decides re: fanout
                result["posted"] = sent
                result["discord_sent"] = sent
                return result
    result["posted"] = sent
    result["discord_sent"] = sent
    log(f"[newsletter] synthesized {len(picks)} item(s)"
        + (f", posted {sent} discord msg(s)" if webhook_url else " (Discord off)"))
    return result


def finalize_newsletter(store: ItemStore, picks: list[IntelItem], blocks: list[str], *,
                        title: str, state_path: Path, log: Callable[[str], object],
                        _state: Optional[dict] = None) -> None:
    """Persist the brief, mark the ledger, and stamp ``picks`` delivered.

    Split out of ``run_newsletter``: call this ONLY after confirming at least one
    delivery surface actually sent the brief — or that none is configured at all (pure centre-only
    mode must still finalize, or it would re-synthesize the same picks every run). See
    ``run_newsletter``'s docstring for why the split exists."""
    state = _state if _state is not None else _load(state_path)
    persisted = False
    try:  # persist the brief for the Wireline UI's Today page (never blocks the send path)
        store.add_newsletter(title or "Daily Brief", "\n\n".join(blocks))
        persisted = True
    except Exception as exc:  # noqa: BLE001
        log(f"[newsletter] persist failed (ledger still marks; items not stamped delivered): {exc!r}")

    from .schema import utcnow
    stamp = utcnow().isoformat(timespec="seconds")
    for it in picks:
        state[it.id] = {"status": "newslettered", "at": stamp, "title": it.title}   # title: story-dedup
    _save(state, state_path)
    if persisted:
        for it in picks:
            it.status = "delivered"
            store.upsert_item(it)
    log(f"[newsletter] finalized: covering {len(picks)} item(s)")
