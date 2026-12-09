"""Listwise model selection for the deep-brief stage (one ``llm_backend`` turn per call).

The cheap scorer is only a junk filter.  ``run_queue_judgement`` is the default: the pool is
shuffled, split into a FIXED number of chunks, and each chunk travels with its full bounded text
and is judged INDEPENDENTLY on its own merits.  Nothing is eliminated and the chunks' picks are
unioned — it is a queue to triage, not a competition.

``run_selection`` (``SELECTION_TOURNAMENT=0``) shows the model every non-junk survivor together,
once, inside one byte budget.  When the model calls fail, the caller falls back to the
deterministic top-scored cutoff.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import llm_backend
from .brief_engine import list_projects
from .schema import IntelItem, model_input_allowed

logger = logging.getLogger(__name__)
_ALLOWED_TAGS = ("actionable", "keep-worthy", "time-sensitive")

# The single listwise pass keeps a fixed byte budget so the one prompt stays a bounded size;
# candidates beyond it are dropped lowest-scored first.
SELECTION_PROMPT_MAX_BYTES = 110_000
_PROFILE_SNIPPET_MAX_BYTES = 8_000
_PROJECTS_MAX_BYTES = 2_000
_TITLE_FLOOR_BYTES = 40
_CONTENT_FLOOR_BYTES = 60
_KIND_MAX_BYTES = 50
_AUTHOR_MAX_BYTES = 80
_HEAT_TITLE_CHARS = 300
_HEAT_REASON_CHARS = 400
_PREFERENCES_MAX_BYTES = 8_000
#: Queue-judgement defaults; the env knobs of the same name override them at CALL time, never at
#: import time — ``.env`` is loaded by the runners after this module is imported.
DEFAULT_CHUNKS = 4
#: Characters of each candidate shown to the judge. Anything longer than ``CONDENSE_THRESHOLD``
#: (3,000) is condensed before scoring and the judge reads that summary, so this shows every
#: candidate whole; the clip only bites when condensing is off or failed for an item.
DEFAULT_HEAT_ITEM_CHARS = 4_500
#: The scoring model's own relevance score at or above this is ALWAYS briefed and NO selection pass may
#: veto it; only what falls below it reaches the judgement.
#: ``proposals`` owns the split, this module owns the number both sides agree on.
AUTO_BRIEF_FLOOR_DEFAULT = 8.0
_PROFILE_PATH = Path(__file__).resolve().parents[2] / "configs" / "profile.md"
# The queue judgement sends whole chunks, so it can read the full bounded profile.
_PROFILE_CLIP = 32_000
_JUDGEMENT_PROFILE_MAX_BYTES = 32_000

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json(text: str) -> Optional[dict]:
    """Return a dict from a fenced JSON block, a bare reply, or its outermost object."""
    for blob in reversed(_FENCED_JSON_RE.findall(text or "")):
        try:
            value = json.loads(blob)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    stripped = (text or "").strip()
    for candidate in (stripped, stripped[stripped.find("{"): stripped.rfind("}") + 1]):
        if candidate.startswith("{"):
            try:
                value = json.loads(candidate)
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass
    return None


def load_profile_snippet(path: Path = _PROFILE_PATH, *, clip: int = _PROFILE_CLIP) -> str:
    """Read the bounded operator profile, or return an empty string when unavailable."""
    try:
        return path.read_text(encoding="utf-8")[:clip].strip()
    except OSError:
        return ""


def _full_profile(path: Path) -> str:
    """Read the whole operator profile, or return an empty string when unreadable."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


SelectionPick = tuple[IntelItem, int, list[str], str]


@dataclass
class SelectionResult:
    """Outcome of the one listwise pass; ranks are one-based model-order positions.

    ``pool`` is the candidate count handed in; ``shown`` is how many rows actually fit the
    byte-budgeted prompt. shown < pool means the byte budget silently hid candidates from the model —
    callers MUST surface that, or most of a large pool can vanish with no journal line saying so
    (a logging-only report is easy to lose to an unconfigured handler)."""

    ok: bool
    picks: list[SelectionPick] = field(default_factory=list)
    error: str = ""
    shown: int = 0
    pool: int = 0
    #: Queue judgement only: how many the CHUNKS picked in total.  There is no final round and no
    #: ceiling, so this equals ``len(picks)``; it stays so callers can report "the model wanted N"
    #: without recomputing it, and so a degraded partial run is legible.
    heat_picks: int = 0


def _one_line(value: object, *, clip: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= clip else text[: clip - 1].rsplit(" ", 1)[0] + "…"

def _clip_bytes(value: object, limit: int) -> str:
    """Collapse ``value`` to one line and fit it in ``limit`` UTF-8 bytes."""
    text = " ".join(str(value or "").split())
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return text
    if limit <= 0:
        return ""
    if limit <= len("…".encode("utf-8")):
        return encoded[:limit].decode("utf-8", errors="ignore")
    prefix = encoded[: limit - len("…".encode("utf-8"))]
    return prefix.decode("utf-8", errors="ignore").rstrip() + "…"


def _candidate_row(index: int, item: IntelItem, allowance: int) -> str:
    """Render one row, spending its byte allowance on content, then title."""
    kind = _clip_bytes(item.source_kind, _KIND_MAX_BYTES)
    author = _clip_bytes(item.author or "-", _AUTHOR_MAX_BYTES)
    title = _clip_bytes(item.title or "(untitled)", SELECTION_PROMPT_MAX_BYTES)
    content = _clip_bytes(
        item.enrichment.get("condensed") or item.text or item.summary or "",
        SELECTION_PROMPT_MAX_BYTES,
    )

    def render() -> str:
        return (
            f"[{index}] source_kind={kind} | author={author} | score={_score(item):.1f}\n"
            f"    title: {title}\n"
            f"    content: {content}"
        )

    row = render()
    excess = len(row.encode("utf-8")) - allowance
    if excess > 0:
        content_bytes = len(content.encode("utf-8"))
        content = _clip_bytes(
            content,
            max(min(_CONTENT_FLOOR_BYTES, content_bytes), content_bytes - excess),
        )
        row = render()
        excess = len(row.encode("utf-8")) - allowance
    if excess > 0:
        title_bytes = len(title.encode("utf-8"))
        title = _clip_bytes(
            title,
            max(min(_TITLE_FLOOR_BYTES, title_bytes), title_bytes - excess),
        )
        row = render()
    return row


def _score(item: IntelItem) -> float:
    return float(item.scores.get("relevance_to_me", item.scores.get("relevance", 0.0)) or 0.0)


def build_selection_prompt(
    candidates: list[IntelItem], *, ceiling: int, profile: str = "",
    projects: Optional[list[str]] = None,
) -> str:
    """Build a byte-bounded prompt over the largest highest-scored candidate subset."""
    profile_block = profile.strip() or "(profile unavailable)"
    if len(profile_block.encode("utf-8", errors="replace")) > _PROFILE_SNIPPET_MAX_BYTES:
        encoded = profile_block.encode("utf-8", errors="replace")
        prefix = encoded[: _PROFILE_SNIPPET_MAX_BYTES - len("…".encode("utf-8"))]
        profile_block = prefix.decode("utf-8", errors="ignore").rstrip() + "…"
    project_block = _clip_bytes(", ".join(projects or []) or "(none discovered)", _PROJECTS_MAX_BYTES)
    prefix = (
        "You see every survivor of the junk filter for this run. Pick the items genuinely worth "
        "a deep read for this operator — typically 15-60, pick fewer on thin days, NEVER more "
        f"than {ceiling}. For each pick: tags (actionable / keep-worthy / time-sensitive, multi "
        "allowed) + one line why. Rank picks best-first.\n\n"
        f"OPERATOR PROFILE SNIPPET:\n{profile_block}\n\n"
        f"ACTIVE PROJECTS:\n{project_block}\n\n"
        "CANDIDATES (use the bracketed zero-based index as i):\n"
    )
    suffix = (
        "\n\nReturn ONLY strict JSON with exactly this shape:\n"
        '{"picks":[{"i":N,"tags":["actionable"],"why":"one line"}]}\n'
        f"Valid tags are exactly: {', '.join(_ALLOWED_TAGS)}. Never return more than {ceiling} picks."
    )

    fixed_bytes = len((prefix + suffix).encode("utf-8"))
    separators = max(0, len(candidates) - 1)
    candidate_bytes = max(0, SELECTION_PROMPT_MAX_BYTES - fixed_bytes - separators)
    allowance = candidate_bytes // len(candidates) if candidates else 0
    rows = [
        (index, item, _candidate_row(index, item, allowance))
        for index, item in enumerate(candidates)
    ]
    total_bytes = fixed_bytes + separators + sum(len(row.encode("utf-8")) for _, _, row in rows)
    if total_bytes > SELECTION_PROMPT_MAX_BYTES:
        dropped: set[int] = set()
        for index, _item, row in sorted(rows, key=lambda candidate: (_score(candidate[1]), candidate[0])):
            previous_count = len(rows) - len(dropped)
            total_bytes -= len(row.encode("utf-8")) + (1 if previous_count > 1 else 0)
            dropped.add(index)
            if total_bytes <= SELECTION_PROMPT_MAX_BYTES:
                break
        logger.info(
            "[selection] prompt budget: dropped %d lowest-scored of %d",
            len(dropped), len(candidates),
        )
        rows = [candidate for candidate in rows if candidate[0] not in dropped]

    prompt = prefix + "\n".join(row for _, _, row in rows) + suffix
    if len(prompt.encode("utf-8")) > SELECTION_PROMPT_MAX_BYTES:
        raise ValueError("selection prompt fixed scaffold exceeds its byte budget")
    return prompt


def parse_selection_output(
    raw: str, *, candidates: list[IntelItem], ceiling: int,
) -> Optional[list[SelectionPick]]:
    """Parse a bare or fenced selection reply; ``None`` means caller must fall back."""
    block = _extract_json(raw)
    if not isinstance(block, dict) or not isinstance(block.get("picks"), list):
        return None

    picks: list[SelectionPick] = []
    seen: set[int] = set()
    limit = max(0, ceiling)
    if limit == 0:
        return []
    for entry in block["picks"]:
        if not isinstance(entry, dict):
            continue
        raw_index = entry.get("i")
        if isinstance(raw_index, bool) or not isinstance(raw_index, (int, str)):
            continue
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if not (0 <= index < len(candidates)) or index in seen:
            continue
        raw_tags = entry.get("tags")
        tags: list[str] = []
        if isinstance(raw_tags, list):
            for value in raw_tags:
                tag = str(value).strip().lower()
                if tag in _ALLOWED_TAGS and tag not in tags:
                    tags.append(tag)
        why = _one_line(entry.get("why", ""), clip=300)
        picks.append((candidates[index], len(picks) + 1, tags, why))
        seen.add(index)
        if len(picks) >= limit:
            break
    return picks


def run_selection(
    candidates: list[IntelItem], *, ceiling: int,
    oneshot: Callable[..., tuple[bool, str, str]] = functools.partial(
        llm_backend.complete, purpose="selection"
    ),
    timeout: int = 900,
) -> SelectionResult:
    """Run exactly one listwise selection pass over ``candidates``."""
    candidates = [it for it in candidates if model_input_allowed(it.source, it.source_kind)]
    if not candidates:
        return SelectionResult(ok=True)
    prompt = build_selection_prompt(
        candidates,
        ceiling=ceiling,
        profile=load_profile_snippet(_PROFILE_PATH),
        projects=list_projects(),
    )
    shown = len(re.findall(r"^\[\d+\] source_kind=", prompt, re.MULTILINE))
    ok, output, error = oneshot(prompt, timeout=timeout)
    if not ok:
        return SelectionResult(ok=False, error=error, shown=shown, pool=len(candidates))
    picks = parse_selection_output(output, candidates=candidates, ceiling=ceiling)
    if picks is None:
        return SelectionResult(ok=False, error="selection reply had no parseable picks JSON",
                               shown=shown, pool=len(candidates))
    return SelectionResult(ok=True, picks=picks, shown=shown, pool=len(candidates))


# --- queue judgement: independent chunks of full-text candidates, unioned ---------------------

#: Appended verbatim to every judgement instruction.
_JSON_CONTRACT = (
    "Return ONLY strict JSON with exactly this shape:\n"
    '{"picks":[{"i":N,"tags":["actionable"],"why":"one line"}]}\n'
    "The i field is the bracketed index inside this part; it restarts at 0 for every part.\n"
    "Valid tags are exactly: " + ", ".join(_ALLOWED_TAGS) + "."
)


def _env_int(name: str, default: int) -> int:
    """Read an int knob, tolerating a non-integer value (same style as ``SELECTION_CEILING``)."""
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _clip_chars(value: object, limit: int) -> str:
    """Trim ``value`` to ``limit`` CHARACTERS, keeping its line structure (unlike ``_one_line``)."""
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _bounded_block(text: str, limit: int) -> str:
    """Fit ``text`` in ``limit`` UTF-8 bytes without collapsing its newlines."""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return text
    prefix = encoded[: max(0, limit - len("…".encode("utf-8")))]
    return prefix.decode("utf-8", errors="ignore").rstrip() + "…"


def _heat_payload(items: list[IntelItem], *, item_chars: int) -> str:
    """Render one chunk's candidate block: a header line per item, then up to ``item_chars`` of text.

    No score is shown: the chunks exist precisely so the cheap scorer stops gatekeeping what
    the model may consider, and an in-chunk score would smuggle that ordering back in.  Its PROSE
    reason DOES travel (``provenance.relevance_reason``): two or three
    sentences on what the item is and why it might matter to this operator, context the cheap
    pass wrote down and which carries no ranking with it."""
    blocks: list[str] = []
    for index, item in enumerate(items):
        kind = _clip_bytes(item.source_kind, _KIND_MAX_BYTES)
        author = _clip_bytes(item.author or "-", _AUTHOR_MAX_BYTES)
        title = _one_line(item.title or "(untitled)", clip=_HEAT_TITLE_CHARS)
        reason = _one_line(item.provenance.get("relevance_reason") or "", clip=_HEAT_REASON_CHARS)
        body = _clip_chars(
            item.enrichment.get("condensed") or item.text or item.summary or "", item_chars,
        )
        header = f"[{index}] source_kind={kind} | author={author} | title={title}"
        if reason:
            header += f"\nprior note (earlier cheap pass): {reason}"
        blocks.append(f"{header}\n\n{body or '(no text)'}")
    return "\n\n---\n\n".join(blocks)


def _chunk_prompt(
    *, number: int, total: int, count: int, profile: str, projects: str, preferences: str,
    payload: str,
) -> str:
    """The whole prompt for one chunk: instructions, context, then the candidate blocks.

    It deliberately carries no target number, no upper bound and no comparison between items.
    The chunks are an arbitrary split of ONE queue, so anything
    that reads as a per-chunk budget would punish an item for the accident of its chunk."""
    learned = (
        f"LEARNED DISMISS PREFERENCES (what the operator has asked us to stop sending):\n"
        f"{preferences}\n\n"
        if preferences else ""
    )
    return (
        f"Judge the {count} candidate items below, from this run (part {number} of {total} of "
        "one queue), one block per item, each starting with a bracketed zero-based index.\n\n"
        "This is a QUEUE to triage, not a competition. The items are not competing with each "
        "other, nothing here is being eliminated, and the split into parts is arbitrary — an "
        "item must never be dropped because something else in this part looked better. Judge "
        "EVERY item below on its own merits and return every single one that is genuinely "
        "worth a full deep read for this operator. There is no target number and no upper bound: "
        "if most of this part deserves a deep read, return most of it; if two items do, "
        "return two. Do NOT ration, and do NOT stop or skip a worthy item because you have "
        "already picked several.\n\n"
        "Some blocks carry a 'prior note' written by an earlier, cheaper pass, describing what "
        "the item is and why it might matter. Treat it as context, not as a verdict: that pass "
        "saw less of the item than you can see.\n\n"
        f"For each pick: tags ({' / '.join(_ALLOWED_TAGS)}, multi allowed) + one line why. Rank "
        "picks best-first.\n\n"
        f"OPERATOR PROFILE:\n{profile}\n\n"
        f"{learned}"
        f"ACTIVE PROJECTS:\n{projects}\n\n" + _JSON_CONTRACT
        + f"\n\nCANDIDATES (part {number} of {total}):\n\n{payload}"
    )


def _reranked(picks: list[SelectionPick]) -> list[SelectionPick]:
    """Renumber ranks one-based over the union (each chunk's ranks are chunk-local).

    Nothing is truncated: the ceiling died with the final round, because a cap only makes sense
    in a competition."""
    return [
        (item, position + 1, tags, why)
        for position, (item, _rank, tags, why) in enumerate(picks)
    ]


def _chunked(pool: list[IntelItem], chunks: int) -> list[list[IntelItem]]:
    """Split ``pool`` into ``chunks`` roughly equal parts; the last absorbs the remainder.

    The chunk COUNT is fixed and the chunk SIZE floats. A fixed size would quietly turn every
    new source into another model call; adding sources should leave the call count unchanged."""
    if chunks <= 1 or len(pool) < chunks:
        return [pool]
    size = len(pool) // chunks
    parts = [pool[start * size:(start + 1) * size] for start in range(chunks - 1)]
    parts.append(pool[(chunks - 1) * size:])
    return parts


def run_queue_judgement(
    candidates: list[IntelItem], *,
    oneshot: Callable[..., tuple[bool, str, str]] = functools.partial(
        llm_backend.complete, purpose="selection"
    ),
    timeout: int = 900, chunks: int = DEFAULT_CHUNKS,
    item_chars: int = DEFAULT_HEAT_ITEM_CHARS, seed: Optional[int] = None,
    preferences: str = "",
) -> SelectionResult:
    """Judge a QUEUE: every candidate is read on its own merits and nothing is eliminated.

    The single-pass ``run_selection`` fits the whole pool into one byte budget, so it deletes the
    lowest-scored candidates and clips the survivors to a couple of hundred bytes each.  Here the
    pool is shuffled (score order would rebuild the very gatekeeper this removes), split into
    ``chunks`` parts purely to keep each model call a sane size, and each part carries up to
    ``item_chars`` of each item's body.  The parts are judged INDEPENDENTLY
    and their picks are UNIONED — there is no final round and no ceiling, because both only make
    sense in a competition that eliminates items, and this one does not.

    ``candidates`` is only what the caller still wants judged: ``proposals`` has already removed
    everything at or above ``AUTO_BRIEF_FLOOR_DEFAULT``, which is briefed unconditionally.
    ``preferences`` is the learned dismiss file the cheap scorer already reads; selection could
    not see it until now.

    Failures follow the house convention: a partial failure fails open (continue with the chunks
    that answered), a total wipeout fails closed so the caller falls back to the top-scored cutoff.
    ``ok=True`` with a non-empty ``error`` means the result is such a degraded one.  ``seed``
    makes the shuffle deterministic for tests.
    """
    candidates = [it for it in candidates if model_input_allowed(it.source, it.source_kind)]
    if not candidates:
        return SelectionResult(ok=True)
    if chunks == DEFAULT_CHUNKS:
        chunks = _env_int("SELECTION_CHUNKS", DEFAULT_CHUNKS)
    if item_chars == DEFAULT_HEAT_ITEM_CHARS:
        item_chars = _env_int("SELECTION_HEAT_ITEM_CHARS", DEFAULT_HEAT_ITEM_CHARS)
    item_chars = max(1, item_chars)

    pool = list(candidates)
    random.Random(seed).shuffle(pool)
    parts = _chunked(pool, chunks)

    profile = _bounded_block(
        _full_profile(_PROFILE_PATH) or "(profile unavailable)",
        _JUDGEMENT_PROFILE_MAX_BYTES,
    )
    projects = _clip_bytes(", ".join(list_projects()) or "(none discovered)", _PROJECTS_MAX_BYTES)
    learned = _bounded_block(preferences.strip(), _PREFERENCES_MAX_BYTES)

    shown = 0
    picked: list[SelectionPick] = []
    failures: list[str] = []
    for number, part in enumerate(parts, start=1):
        shown += len(part)
        ok, output, error = oneshot(
            _chunk_prompt(number=number, total=len(parts), count=len(part),
                          profile=profile, projects=projects, preferences=learned,
                          payload=_heat_payload(part, item_chars=item_chars)),
            timeout=timeout,
        )
        picks = (
            parse_selection_output(output, candidates=part, ceiling=len(part)) if ok else None
        )
        if picks is None:
            failures.append(f"chunk {number}/{len(parts)}: "
                            f"{error or 'reply had no parseable picks JSON'}")
            continue
        picked.extend(picks)

    if failures and len(failures) == len(parts):
        return SelectionResult(ok=False, shown=shown, pool=len(candidates),
                               error="every judgement chunk failed — " + "; ".join(failures)[:400])
    if failures:
        logger.warning("[selection] %d of %d judgement chunks failed: %s",
                       len(failures), len(parts), "; ".join(failures)[:400])

    return SelectionResult(ok=True, picks=_reranked(picked), error="; ".join(failures)[:400],
                           shown=shown, pool=len(candidates), heat_picks=len(picked))
