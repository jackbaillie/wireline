"""Argus — the scoring layer. Personalized relevance scorer (Phase 2.5).

Reads the operator interest profile (`configs/profile.md`) and scores each item
`relevance_to_me` 0-10 with a one-line reason, using a cheap LLM. Lane-agnostic: the same
scorer runs over feed / X / any items in the store — personalization is built once.

Separation of concerns:
- The user's *interests* come from `profile.md`, injected at runtime as reference data.
- The scoring *mechanics* (scale, boosts) are encoded in ``SCORER_SYSTEM``.
- The profile is treated as reference only; the model is told to ignore any routing/output
  prose in it and return just the score JSON, so profile text can't hijack the response.

The LLM client is a small Protocol so the pure prompt-building/parsing logic is unit-tested
without network. ``BackendClient`` is the runtime implementation (``intel.llm_backend``, scoring role).
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence

from . import llm_backend, vocabulary
from .llm_backend import ProviderError, ProviderTruncationError
from .schema import IntelItem, model_input_allowed
from .store import ItemStore

logger = logging.getLogger(__name__)

_RAW_BODY_LIMIT = 3000        # raw text read up to the condense threshold — no truncated front under it
_CONDENSED_READ_LIMIT = 4000  # condensed summaries (~2500) are read essentially whole

# Controlled topic-tag vocabulary — the configured collections (``intel.vocabulary``) are the
# SINGLE source of truth for the scorer prompts (below) and every consumer of the tag slugs.
# ``other`` covers items no collection fits. The model may coin a close variant when none fits
# (see ``_normalize_topic_tag``; the tag is best-effort, not the contract). Wireline UI facets are
# built from ``provenance["topic_tag"]``.
SUBJECT_TOPIC_TAG_VOCAB = tuple(c["slug"] for c in vocabulary.COLLECTIONS)
TOPIC_TAG_VOCAB = SUBJECT_TOPIC_TAG_VOCAB + ("other",)
# The exact tagging clause, reused verbatim in both scorer prompts (single-item and batch) so the
# vocabulary + slug-loose rule live in one place.
TOPIC_TAG_GUIDANCE = (
    "one lowercase kebab-case tag for the item's primary topic — prefer one of: "
    + ", ".join(TOPIC_TAG_VOCAB)
    + "; coin a close variant only if none fits"
)

SCORER_SYSTEM = (
    """You are a personal relevance filter. You receive an OPERATOR INTEREST \
PROFILE describing what one specific person wants to see, plus a single content item. Rate how \
relevant the item is to THAT person, 0-10.

Scale: 10 = urgent/extremely aligned (needed action, an edge in an area the profile names, or project \
impact); 8-9 strong match; 6-7 useful & substantive; 4-5 maybe; 2-3 weak; 0-1 noise/off-topic.
Score the SIGNAL — the underlying development on a topic the operator cares about — NOT the polish, \
sourcing, or immediate actionability of the post. A real signal (a named new model/tool/agent/method, \
a concrete technique in an area the profile names, a notable incident, outage or exploit) counts even as an \
unsourced hype tweet.
Boost: tied to their active projects; connects multiple interests; early vs mainstream; primary \
evidence is a mild tiebreaker.
Downweight to 0-2 ONLY genuinely empty / no-signal content (pure shilling, "gm"/engagement-bait with \
no underlying news, off-topic). Do NOT floor a relevant signal for being unsourced, hype-styled, or \
not-immediately-actionable — those are confidence/routing factors, not relevance.
DELIBERATE SAVES: source_kind x_bookmark or youtube_save means the operator PERSONALLY saved \
this item — revealed interest. Score the capability, channel, or opportunity they most plausibly \
saved it for (an idea seed counts, per the profile), not the post's polish or completeness. A \
playful demo, "gimmick", or launch announcement of a REAL new capability/channel is not noise; \
reserve 0-2 for saves with truly no identifiable signal.

You may also receive LEARNED PREFERENCES — short lessons distilled from the operator's past \
decisions (things they've explicitly declined and why). Honor SPECIFIC declined patterns (a named \
topic/source/format they rejected); do NOT generalize them into suppressing a whole area of interest.

The profile may contain prose about routing or output formatting — IGNORE that. Your job is to \
score this item AND write a short brief for the operator's daily digest.

Respond with ONLY a JSON object, nothing else:
{"relevance_to_me": <number 0-10>, "reason": "<2-3 sentences for the operator's digest: what this \
item actually is (the key fact / name / number), then why it matters to THEM (tie to their interests) \
— or end 'FYI only' if it barely does. Concrete and specific; never mention scoring or relevance.>", \
"topic_tag": "<"""
    + TOPIC_TAG_GUIDANCE
    + """>"}"""
)

SCORER_USER = """OPERATOR INTEREST PROFILE:
{profile}
{preferences_block}
CONTENT ITEM:
source: {source} / {source_kind}
title: {title}
author: {author}
url: {url}
baseline_score: {baseline}
tags: {tags}
body: {body}

Return only the JSON."""

# Keep the scoring rules single-sourced: the batch system prompt differs only where singular wording
# and the response contract must change. The profile/routing guardrails and scale remain byte-for-byte
# the same as ``SCORER_SYSTEM``.
_SCORER_BATCH_GUIDANCE = (
    SCORER_SYSTEM.split("\n\nRespond with ONLY a JSON object, nothing else:", 1)[0]
    .replace(
        "plus a single content item. Rate how relevant the item is to THAT person, 0-10.",
        "plus numbered content items. Rate how relevant EACH item is to THAT person, 0-10.",
        1,
    )
    .replace(
        "score this item AND write a short brief",
        "score EACH item AND write a short brief",
        1,
    )
)
SCORER_BATCH_SYSTEM = (
    _SCORER_BATCH_GUIDANCE
    + """

Respond with ONLY a JSON array of objects, one per numbered item, nothing else:
[{"item": <1-based index>, "relevance_to_me": <number 0-10>, "reason": "<2-3 sentences for the \
operator's digest: what this item actually is (the key fact / name / number), then why it matters to \
THEM (tie to their interests) — or end 'FYI only' if it barely does. Concrete and specific; never \
mention scoring or relevance.>", "topic_tag": "<"""
    + TOPIC_TAG_GUIDANCE
    + """>"}]
Every numbered item MUST appear exactly once. No prose, no markdown, no code fences."""
)

SCORER_BATCH_USER = """OPERATOR INTEREST PROFILE:
{profile}
{preferences_block}CONTENT ITEMS:
{items}

Return only the JSON array."""


class LLMClient(Protocol):
    """Minimal text-in/text-out completion client."""

    def complete(self, system: str, user: str) -> str: ...


def _score_body(item: IntelItem) -> str:
    """Body the scorer reads: the condensed summary whole if present, else raw up to the threshold."""
    condensed = (item.enrichment.get("condensed") or "").strip()
    if condensed:
        return condensed[:_CONDENSED_READ_LIMIT]
    raw = (item.text or item.summary or "").strip()
    return raw[:_RAW_BODY_LIMIT] + "…" if len(raw) > _RAW_BODY_LIMIT else raw


def build_scoring_prompt(
    profile_text: str, item: IntelItem, preferences_text: str = ""
) -> tuple[str, str]:
    """Pure: build (system, user) prompts for one item. No network.

    ``preferences_text`` is the optional learned-preferences memory (dismiss-comment feedback); when
    present it's injected as its own section so the model can downweight previously-declined patterns.
    """
    if not model_input_allowed(item.source, item.source_kind):
        raise ValueError("source is not eligible for model input")
    body = _score_body(item)
    prefs = preferences_text.strip()
    preferences_block = (
        f"\nLEARNED PREFERENCES (past operator decisions — honor these):\n{prefs}\n" if prefs else ""
    )
    user = SCORER_USER.format(
        profile=profile_text.strip(),
        preferences_block=preferences_block,
        source=item.source,
        source_kind=item.source_kind,
        title=item.title,
        author=item.author or "-",
        url=item.url,
        baseline=item.scores.get("relevance", "-"),
        tags=", ".join(item.tags) if item.tags else "-",
        body=body or "-",
    )
    return SCORER_SYSTEM, user

def build_batch_scoring_prompt(
    profile_text: str, items: Sequence[IntelItem], preferences_text: str = ""
) -> tuple[str, str]:
    """Pure: build one scoring prompt containing the profile once and N numbered content items."""
    if not items:
        raise ValueError("batch scoring requires at least one item")

    prefs = preferences_text.strip()
    preferences_block = (
        f"\nLEARNED PREFERENCES (past operator decisions — honor these):\n{prefs}\n" if prefs else ""
    )
    item_blocks = []
    for index, item in enumerate(items, 1):
        if not model_input_allowed(item.source, item.source_kind):
            raise ValueError("source is not eligible for model input")
        item_blocks.append(
            """ITEM {index}:
source: {source} / {source_kind}
title: {title}
author: {author}
url: {url}
baseline_score: {baseline}
tags: {tags}
body: {body}""".format(
                index=index,
                source=item.source,
                source_kind=item.source_kind,
                title=item.title,
                author=item.author or "-",
                url=item.url,
                baseline=item.scores.get("relevance", "-"),
                tags=", ".join(item.tags) if item.tags else "-",
                body=_score_body(item) or "-",
            )
        )
    user = SCORER_BATCH_USER.format(
        profile=profile_text.strip(),
        preferences_block=preferences_block,
        items="\n\n".join(item_blocks),
    )
    return SCORER_BATCH_SYSTEM, user


def _normalize_topic_tag(raw: Any) -> str:
    """Pure: normalize a model-emitted topic tag to a clean kebab slug; '' when absent/unusable.

    Best-effort by contract — the score is the contract, the tag is not: whitespace/underscores → '-',
    lowercased, anything outside [a-z0-9-] dropped, repeat/edge dashes collapsed. Never raises.
    """
    if not isinstance(raw, str):
        return ""
    slug = raw.strip().lower()
    slug = re.sub(r"[\s_]+", "-", slug)          # internal whitespace/underscores → single dash
    slug = re.sub(r"[^a-z0-9-]", "", slug)       # drop anything not slug-safe
    slug = re.sub(r"-+", "-", slug).strip("-")   # collapse repeats, trim edges
    return slug


def parse_score_response(text: str) -> tuple[float, str, str]:
    """Pure: extract (relevance_to_me, reason, topic_tag) from a model response. Tolerant of fences/prose.

    Raises ValueError if no usable SCORE is found — the score is the contract. The ``topic_tag`` is
    best-effort: a missing/malformed tag normalizes to '' and never raises (a valid score still returns).
    """
    if not text:
        raise ValueError("empty response")
    # grab the first {...} JSON object, even if wrapped in ```json fences or prose
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in response: {text[:120]!r}")
    data = json.loads(match.group(0))
    raw = data.get("relevance_to_me", data.get("score"))
    if raw is None:
        raise ValueError("no relevance_to_me/score key")
    score = float(raw)
    if not math.isfinite(score):  # json.loads accepts NaN and Infinity; NaN would clamp to 10
        raise ValueError(f"non-finite score {raw!r}")
    score = max(0.0, min(10.0, score))
    reason = str(data.get("reason", "")).strip()
    tag = _normalize_topic_tag(data.get("topic_tag"))
    return score, reason, tag

def parse_batch_score_response(
    text: str, item_count: int
) -> dict[int, tuple[float, str, str]]:
    """Pure: parse usable indexed results from a batch response.

    Fences and surrounding prose are tolerated. Missing, malformed, duplicate, non-finite, or
    out-of-range entries are omitted so their callers can retry those items through the unchanged
    single-item scorer. Scores are deliberately not clamped here: an invalid batch entry must fall
    back rather than silently changing what the model returned.
    """
    if not text:
        raise ValueError("empty response")
    if item_count < 1:
        raise ValueError("item_count must be positive")

    decoder = json.JSONDecoder()
    data: Optional[list[Any]] = None
    fallback_array: Optional[list[Any]] = None
    for match in re.finditer(r"\[", text):
        try:
            candidate, _end = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if not isinstance(candidate, list):
            continue
        if any(isinstance(entry, dict) and "item" in entry for entry in candidate):
            data = candidate
            break
        if fallback_array is None:
            fallback_array = candidate
    if data is None:
        data = fallback_array
    if data is None:
        raise ValueError(f"no JSON array in response: {text[:120]!r}")

    results: dict[int, tuple[float, str, str]] = {}
    invalid_indexes: set[int] = set()
    for entry in data:
        if not isinstance(entry, dict):
            continue
        index = entry.get("item")
        if type(index) is not int or not 1 <= index <= item_count:
            continue
        if index in results or index in invalid_indexes:
            invalid_indexes.add(index)
            results.pop(index, None)
            continue

        raw_score = entry.get("relevance_to_me", entry.get("score"))
        try:
            if raw_score is None or isinstance(raw_score, bool):
                raise ValueError("missing or boolean score")
            score = float(raw_score)
        except (TypeError, ValueError):
            invalid_indexes.add(index)
            continue
        if not math.isfinite(score) or not 0.0 <= score <= 10.0:
            invalid_indexes.add(index)
            continue

        reason = str(entry.get("reason", "")).strip()
        tag = _normalize_topic_tag(entry.get("topic_tag"))
        results[index] = (score, reason, tag)
    return results


def apply_topic_tag(item: IntelItem, tag: str) -> None:
    """Write a topic tag onto an item in place: authoritative provenance + case-insensitive tags[].

    One home for the tag-writing rule (used by the scorer's ``_apply_result``):
    ``provenance["topic_tag"]`` is the single authoritative facet,
    and the same slug is mirrored into ``tags[]`` only if absent case-insensitively — sources put
    their own tags there, so we never duplicate one already emitted and never drop an existing tag. An
    empty/falsy ``tag`` is a no-op (a malformed/absent tag must not touch the item).
    """
    if not tag:
        return
    item.provenance["topic_tag"] = tag  # authoritative single tag for centre facets
    # append to tags[] if absent case-insensitively — sources put their own tags here; never drop them
    if not any(t.lower() == tag for t in item.tags):
        item.tags.append(tag)


# An item whose reply cannot be scored (unparseable, truncated) is retried on later runs up to
# ``SCORER_MAX_ATTEMPTS`` times, then left unscored, so one bad item does not cost a call every
# run. The count lives in enrichment, as condense's does (``condense.ATTEMPTS_KEY``). A failed
# call (outage, rejected key, rate limit) is not the item's doing and does not count.
SCORE_ATTEMPTS_KEY = "score_attempts"
DEFAULT_MAX_ATTEMPTS = 3


def score_attempts(item: IntelItem) -> int:
    """How many scoring replies for this item were unusable (0 when none were)."""
    try:
        return int(item.enrichment.get(SCORE_ATTEMPTS_KEY) or 0)
    except (TypeError, ValueError):
        return 0


def max_attempts_setting() -> int:
    """``SCORER_MAX_ATTEMPTS`` (0 = unlimited), default 3; blank or invalid means the default."""
    try:
        return int(os.getenv("SCORER_MAX_ATTEMPTS", "") or DEFAULT_MAX_ATTEMPTS)
    except ValueError:
        return DEFAULT_MAX_ATTEMPTS


def _counts_against_item(exc: Exception) -> bool:
    return not isinstance(exc, ProviderError) or isinstance(exc, ProviderTruncationError)


@dataclass
class ProfileScorer:
    """Scores items against the operator profile (+ learned preferences) and writes into the store."""

    client: LLMClient
    profile_text: str
    preferences_text: str = ""
    max_attempts: int = DEFAULT_MAX_ATTEMPTS  # 0 = unlimited

    # provider-failure telemetry (alert-only; the runner reads these after a batch to tell "one flaky
    # item" from a provider outage). Not constructor args — reset at the start of each score_store run.
    last_attempted: int = field(default=0, init=False, repr=False)
    last_failures: int = field(default=0, init=False, repr=False)
    last_provider_error: Optional[ProviderError] = field(default=None, init=False, repr=False)
    last_given_up: int = field(default=0, init=False, repr=False)  # skipped: attempts used up

    @classmethod
    def from_path(
        cls, client: LLMClient, profile_path: str | Path,
        preferences_path: str | Path | None = None,
    ) -> "ProfileScorer":
        """Load the profile, plus the learned-preferences file if it exists.

        ``preferences_path`` defaults to ``preferences-learned.md`` beside the profile (gitignored,
        maintained by the dashboard's dismiss-with-comment feedback). Absent file → no preferences.
        """
        profile_path = Path(profile_path)
        text = profile_path.read_text(encoding="utf-8")
        prefs_path = Path(preferences_path) if preferences_path else profile_path.parent / "preferences-learned.md"
        prefs = prefs_path.read_text(encoding="utf-8") if prefs_path.exists() else ""
        return cls(client=client, profile_text=text, preferences_text=prefs,
                   max_attempts=max_attempts_setting())

    def score(self, item: IntelItem) -> tuple[float, str, str]:
        system, user = build_scoring_prompt(self.profile_text, item, self.preferences_text)
        try:
            return parse_score_response(self.client.complete(system, user))
        except ProviderTruncationError:
            # A single-item answer is ~100 tokens, so hitting the ceiling means the upstream's
            # reasoning ran away (all reasoning tokens, zero content). One retry
            # without reasoning; only BackendClient raises this, so the kwarg is safe.
            logger.warning("scorer reply truncated for %s; retrying once without reasoning", item.id)
            return parse_score_response(self.client.complete(system, user, reasoning=False))

    @staticmethod
    def _apply_result(item: IntelItem, score: float, reason: str, tag: str) -> None:
        """Write one scoring result onto the item in place (shared by score_into + score_store)."""
        item.scores["relevance_to_me"] = score
        item.provenance["relevance_reason"] = reason
        apply_topic_tag(item, tag)
        # raw OR enriched (X lanes enrich first) advance to scored; never regress a later stage
        if item.status in ("raw", "enriched", "scored"):
            item.status = "scored"

    def score_into(self, item: IntelItem) -> tuple[float, str, str]:
        """Score and write relevance_to_me + reason (+ topic tag) onto the item (in place)."""
        score, reason, tag = self.score(item)
        self._apply_result(item, score, reason, tag)
        return score, reason, tag

    def _score_chunk(
        self, items: Sequence[IntelItem]
    ) -> dict[int, tuple[float, str, str]]:
        """Score one chunk, returning its usable 1-based results without touching the store.

        A singleton deliberately takes the existing ``score()`` path. For a malformed batch response,
        an empty/partial mapping lets ``score_store`` persist valid entries first, then retry only the
        absent ones individually.
        """
        if not items:
            return {}
        if len(items) == 1:
            return {1: self.score(items[0])}

        system, user = build_batch_scoring_prompt(
            self.profile_text, items, self.preferences_text
        )
        try:
            response = self.client.complete(system, user)
        except ProviderTruncationError:
            # A truncated BATCH reply is just an unusable batch response: fall through to the
            # existing per-item retry, whose far shorter single-item prompt/answer fits the same
            # ceiling. Other provider errors (402/429/timeout) still fail the chunk fast — retrying
            # 8x against a dead key or a rate limit is the wrong move.
            logger.warning(
                "batch scorer response truncated at the token ceiling; retrying %d items individually",
                len(items),
            )
            return {}
        try:
            return parse_batch_score_response(response, len(items))
        except ValueError:
            logger.warning(
                "batch scorer response unusable; retrying %d items individually",
                len(items),
            )
            return {}

    def _score_store_per_item(
        self, store: ItemStore, items: Sequence[IntelItem], concurrency: int
    ) -> int:
        """The one-call-per-item store path, used for batch sizes <= 1."""
        scored = 0
        if concurrency > 1 and len(items) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = {pool.submit(self.score, it): it for it in items}
                for fut in as_completed(futs):
                    it = futs[fut]
                    try:
                        score, reason, tag = fut.result()
                    except Exception as exc:
                        self._record_item_failure(store, it, exc)
                        continue
                    self._apply_result(it, score, reason, tag)
                    store.upsert_item(it)
                    scored += 1
        else:
            for it in items:
                try:
                    score, reason, tag = self.score(it)
                except Exception as exc:
                    self._record_item_failure(store, it, exc)
                    continue
                self._apply_result(it, score, reason, tag)
                store.upsert_item(it)
                scored += 1
        return scored

    def _reset_run_stats(self) -> None:
        self.last_attempted = 0
        self.last_failures = 0
        self.last_provider_error = None
        self.last_given_up = 0

    def _record_failure(self, exc: Exception) -> None:
        self.last_failures += 1
        if isinstance(exc, ProviderError):
            prev = self.last_provider_error
            if prev is None or (exc.terminal and not prev.terminal):
                self.last_provider_error = exc

    def _record_item_failure(self, store: ItemStore, item: IntelItem, exc: Exception) -> None:
        """Count the failure for the run and, when the reply was unusable, on the item itself
        (persisted at once, on the calling thread, like a success)."""
        self._record_failure(exc)
        if _counts_against_item(exc):
            item.enrichment[SCORE_ATTEMPTS_KEY] = score_attempts(item) + 1
            store.upsert_item(item)

    def score_store(
        self, store: ItemStore, *, limit: int = 2000, concurrency: Optional[int] = None
    ) -> int:
        """Score every stored item lacking relevance_to_me that has scoring attempts left
        (``max_attempts``; the rest are counted in ``last_given_up``). Returns count scored.

        Pending items are grouped by ``SCORER_BATCH_SIZE`` (default 8), and those chunks run
        concurrently because their LLM calls are network-bound. ``SCORER_CONCURRENCY`` therefore
        limits concurrent chunks. Values of ``SCORER_BATCH_SIZE`` <= 1 select the
        one-call-per-item path.

        Worker threads never touch sqlite. As each chunk completes, every usable item is upserted
        separately on this calling thread; malformed/missing batch entries then retry through
        ``score()`` one at a time and are also persisted immediately. A killed run therefore keeps
        every item already written. Failures are counted per item, never per chunk.
        """
        if concurrency is None:
            concurrency = int(os.environ.get("SCORER_CONCURRENCY", "4"))
        batch_size = int(os.environ.get("SCORER_BATCH_SIZE", "8"))
        self._reset_run_stats()
        items = [
            it for it in store.list_items(limit=limit, for_model=True)
            if "relevance_to_me" not in it.scores
        ]
        if self.max_attempts > 0:
            pending = [it for it in items if score_attempts(it) < self.max_attempts]
            self.last_given_up = len(items) - len(pending)
            items = pending
        if not items:
            return 0
        self.last_attempted = len(items)

        if batch_size <= 1:
            return self._score_store_per_item(store, items, concurrency)

        chunks = [items[start:start + batch_size] for start in range(0, len(items), batch_size)]
        scored = 0

        def persist_chunk(
            chunk: Sequence[IntelItem],
            results: dict[int, tuple[float, str, str]],
        ) -> None:
            nonlocal scored
            missing: list[IntelItem] = []
            for index, item in enumerate(chunk, 1):
                result = results.get(index)
                if result is None:
                    missing.append(item)
                    continue
                score, reason, tag = result
                self._apply_result(item, score, reason, tag)
                store.upsert_item(item)
                scored += 1

            # A malformed batch entry never silently loses its item. Persist valid batch results first,
            # then use the exact existing single-item prompt/parser for each absent result.
            for item in missing:
                try:
                    score, reason, tag = self.score(item)
                except Exception as exc:
                    self._record_item_failure(store, item, exc)
                    continue
                self._apply_result(item, score, reason, tag)
                store.upsert_item(item)
                scored += 1

        def record_chunk_failure(chunk: Sequence[IntelItem], exc: Exception) -> None:
            for item in chunk:
                self._record_item_failure(store, item, exc)

        if concurrency > 1 and len(chunks) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = {pool.submit(self._score_chunk, chunk): chunk for chunk in chunks}
                for fut in as_completed(futs):
                    chunk = futs[fut]
                    try:
                        results = fut.result()
                    except Exception as exc:
                        record_chunk_failure(chunk, exc)
                        continue
                    persist_chunk(chunk, results)
        else:
            for chunk in chunks:
                try:
                    results = self._score_chunk(chunk)
                except Exception as exc:
                    record_chunk_failure(chunk, exc)
                    continue
                persist_chunk(chunk, results)
        return scored


@dataclass(frozen=True)
class BackendClient:
    """The runtime ``LLMClient``: one ``llm_backend.generate`` call per completion.

    ``purpose`` picks the role (``scorer`` and ``condense`` run on the scoring role) and tags the
    usage-meter rows. ``reasoning=False`` asks the provider to skip chain-of-thought where it can.
    """

    purpose: str = "scorer"

    def complete(self, system: str, user: str, *, reasoning: Optional[bool] = None) -> str:
        return llm_backend.generate(system, user, purpose=self.purpose, reasoning=reasoning)


# --- scorer calibration review ---------------------------------------------------------------
# The cheap scorer can mis-calibrate. A stronger model reviews a sample of its scores on demand
# and suggests profile/prompt fixes; it never changes scores itself.


def calibration_review(
    store: ItemStore, *, sample: int = 25,
    call: Callable[..., tuple[bool, str, str]] = functools.partial(
        llm_backend.complete, purpose="calibration_review"
    ),
) -> str:
    """Ask the model to critique the cheap scorer's calibration and suggest profile/prompt fixes.

    Samples recently-scored items (score + reason), has the model flag likely mis-scores and
    propose concrete improvements. Returns the suggestions for the operator to
    fold into ``profile.md``. This is the "review the scoring" loop; it does not change scores itself.
    """
    items = [
        it for it in store.list_items(limit=sample * 4, for_model=True)
        if "relevance_to_me" in it.scores
    ][:sample]
    if not items:
        return ""
    rows = "\n".join(
        f"- [{it.scores['relevance_to_me']:.0f}/10] {it.source_kind}: {it.title[:90]} "
        f"— {(it.provenance.get('relevance_reason') or '')[:120]}"
        for it in items
    )
    prompt = (
        "A cheap LLM scores how relevant each item is to the reader (0-10) for a personal digest. "
        "Below are recent items with that score and its one-line reason. Critique the "
        "CALIBRATION: which look mis-scored (too high / too low) or inconsistent with each other "
        "and why, then suggest concrete, specific improvements to the scoring profile/prompt so "
        "it self-corrects. Be brief.\n\n" + rows
    )
    ok, out, err = call(prompt)
    return out if ok else f"(calibration review failed: {err})"
