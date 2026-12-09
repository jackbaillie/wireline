"""Condense long content into a dense, signal-first summary (shared upstream artifact).

Long items (mostly full articles) are otherwise scored/briefed on their truncated front (scorer
1500, brief 6000). We summarize them ONCE here, cheaply, into ``enrichment["condensed"]``, which
the scorer, the brief, and the daily newsletter all reuse. Runs in the collector before scoring. Pure
logic is split from the network call for unit tests.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Protocol

from .schema import IntelItem, model_input_allowed
from . import llm_backend
from .llm_backend import ProviderError
from .store import ItemStore

DEFAULT_THRESHOLD = 3000
DEFAULT_SINGLE_PASS_CAP = 100_000
DEFAULT_TARGET_CHARS = 2500
_CHUNK_SIZE = 50_000
# Give up on an item after this many failed condense runs. Without a bound, one item the provider
# can never summarize is retried on EVERY run forever: a very large item takes the map-reduce path
# (many calls, many minutes), and failing at the last call run after run wastes those calls and can
# push the collector past its systemd timeout. The count lives ON the item so the bound survives
# restarts. Clearing the count (or a shorter body) makes the item eligible again.
DEFAULT_MAX_ATTEMPTS = 3
# The count goes in ENRICHMENT, not provenance: ``upsert_item`` merges provenance PREV-wins
# (store.py ``_merge_preserving_downstream``), so a counter kept there would freeze at 1 and never
# reach the bound. Enrichment is INCOMING-wins, which is also where ``condensed`` already lives.
ATTEMPTS_KEY = "condense_attempts"
LAST_ERROR_KEY = "condense_last_error"

_CONDENSE_SYSTEM = (
    "You compress long content into a dense, factual summary for a personal intelligence pipeline. "
    "Preserve concrete signal: named tools/models/people/companies, numbers, claims, findings, and "
    "topic shifts. Drop sponsor reads, subscribe/like prompts, intros/outros, filler, and repetition. "
    "Be neutral and specific; no preamble and no meta-commentary. Target about {target} characters."
)


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


def _body(item: IntelItem) -> str:
    return (item.text or item.summary or "").strip()


def condense_attempts(item: IntelItem) -> int:
    """How many condense runs have already failed on this item (0 when it has never failed)."""
    try:
        return int(item.enrichment.get(ATTEMPTS_KEY) or 0)
    except (TypeError, ValueError):
        return 0


def should_condense(item: IntelItem, *, threshold: int = DEFAULT_THRESHOLD,
                    max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> bool:
    """True if the item is long enough to condense, isn't condensed yet, and hasn't used up its
    attempts. Idempotent in both directions: a success sets ``condensed``, repeated failures set
    ``enrichment[ATTEMPTS_KEY]``, and either one stops the item coming back next run."""
    if (item.enrichment.get("condensed") or "").strip():
        return False
    if max_attempts > 0 and condense_attempts(item) >= max_attempts:
        return False
    return len(_body(item)) > threshold


def build_condense_prompt(text: str, *, target_chars: int = DEFAULT_TARGET_CHARS) -> tuple[str, str]:
    return _CONDENSE_SYSTEM.format(target=target_chars), f"Content to condense:\n\n{text}"


def chunk_text(text: str, *, chunk_size: int = _CHUNK_SIZE) -> list[str]:
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)] or [""]


@dataclass
class Condenser:
    client: LLMClient
    threshold: int = DEFAULT_THRESHOLD
    single_pass_cap: int = DEFAULT_SINGLE_PASS_CAP
    target_chars: int = DEFAULT_TARGET_CHARS
    chunk_size: int = _CHUNK_SIZE
    model: str = ""
    concurrency: int = 4
    max_per_run: int = 0  # 0 = unlimited; else cap candidates/run so a backlog can't eat the timeout
    max_attempts: int = DEFAULT_MAX_ATTEMPTS  # 0 = unlimited; else stop retrying a failing item

    # provider-failure telemetry (alert-only) — same contract as ProfileScorer; runner reads after a run.
    last_attempted: int = field(default=0, init=False, repr=False)
    last_failures: int = field(default=0, init=False, repr=False)
    last_deferred: int = field(default=0, init=False, repr=False)  # candidates dropped by max_per_run
    last_provider_error: Optional[ProviderError] = field(default=None, init=False, repr=False)

    def _reset_run_stats(self) -> None:
        self.last_attempted = 0
        self.last_failures = 0
        self.last_deferred = 0
        self.last_provider_error = None

    def _record_failure(self, exc: Exception) -> None:
        self.last_failures += 1
        if isinstance(exc, ProviderError):
            prev = self.last_provider_error
            if prev is None or (exc.terminal and not prev.terminal):
                self.last_provider_error = exc

    def _record_item_failure(self, store: ItemStore, item: IntelItem, exc: Exception) -> None:
        """Count this item's failure ON the item and persist it, so a body the provider can never
        summarize stops coming back every run. The write is the same incremental upsert a SUCCESS
        uses, so a mid-run kill keeps the count too."""
        item.enrichment[ATTEMPTS_KEY] = condense_attempts(item) + 1
        item.enrichment[LAST_ERROR_KEY] = str(exc)[:300]
        store.upsert_item(item)  # CALLING thread only (single-connection sqlite)

    @classmethod
    def from_env(cls, client: Optional[LLMClient] = None) -> Optional["Condenser"]:
        """Build from env; ``None`` when the scoring role is not configured (condense then no-ops).
        Condense calls run on the scoring role (``llm_backend``, purpose ``condense``)."""
        if client is None:
            if llm_backend.configuration_error(llm_backend.SCORING):
                return None
            from .scorer import BackendClient
            client = BackendClient(purpose="condense")
        return cls(
            client=client,
            threshold=int(os.environ.get("CONDENSE_THRESHOLD", DEFAULT_THRESHOLD)),
            single_pass_cap=int(os.environ.get("CONDENSE_SINGLE_PASS_CAP", DEFAULT_SINGLE_PASS_CAP)),
            target_chars=int(os.environ.get("CONDENSE_TARGET_CHARS", DEFAULT_TARGET_CHARS)),
            model=llm_backend.model(llm_backend.SCORING),
            concurrency=int(os.environ.get("CONDENSE_CONCURRENCY", 4)),
            max_per_run=int(os.environ.get("CONDENSE_MAX_PER_RUN", 0)),
            max_attempts=int(os.environ.get("CONDENSE_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS)),
        )

    def _once(self, text: str) -> str:
        system, user = build_condense_prompt(text, target_chars=self.target_chars)
        return self.client.complete(system, user).strip()

    def condense_text(self, text: str) -> str:
        """Condense ``text``, mapping over chunks and reducing when it exceeds the single-pass cap.

        The reduce call is best-effort: if it fails, the joined per-chunk summaries are ALREADY a
        usable condensed artifact (each chunk was compressed by the same prompt), so returning them
        beats throwing away every map call's work; discarding them would leave the item a permanent
        candidate that re-runs every map call on every run.
        """
        if len(text) <= self.single_pass_cap:
            return self._once(text)
        parts = [self._once(c) for c in chunk_text(text, chunk_size=self.chunk_size)]
        combined = "\n\n".join(parts)
        if len(combined) > self.single_pass_cap:
            return combined[:self.single_pass_cap]
        try:
            return self._once(combined)
        except ProviderError:
            return combined

    def condense_item(self, item: IntelItem) -> Optional[str]:
        if not model_input_allowed(item.source, item.source_kind):
            raise ValueError("source is not eligible for model input")
        text = _body(item)
        return self.condense_text(text) if text else None

    def _write(self, item: IntelItem, summary: str) -> None:
        item.enrichment["condensed"] = summary
        item.enrichment["condensed_meta"] = {
            "model": self.model,
            "raw_len": len(_body(item)),
            "method": "single" if len(_body(item)) <= self.single_pass_cap else "map-reduce",
        }
        # Reset the retry bookkeeping now that this item succeeded, so an operator reading the row
        # doesn't see "condensed" next to a stale failure count. It must be an explicit 0/"" rather
        # than a `pop`: upsert_item merges enrichment PREV-wins for keys the incoming item omits, so
        # a deleted key is simply resurrected from the stored copy.
        item.enrichment[ATTEMPTS_KEY] = 0
        item.enrichment[LAST_ERROR_KEY] = ""

    def condense_into(self, item: IntelItem) -> bool:
        summary = self.condense_item(item)
        if not summary:
            return False
        self._write(item, summary)
        return True

    def condense_store(
        self, store: ItemStore, *, limit: int = 2000, concurrency: Optional[int] = None,
    ) -> int:
        """Condense every long, not-yet-condensed item; persist each result the instant it lands.

        Writes are incremental (``as_completed`` -> upsert) so a mid-run kill (the systemd timeout)
        keeps whatever already finished instead of losing the whole batch. sqlite is single-
        connection: EVERY store write stays on this calling thread — workers only run the LLM call.

        ``max_per_run`` (>0) caps how many candidates one run condenses. ``list_items`` is newest-
        first, so the freshest backlog is condensed and the overflow is deferred to the next run —
        ``should_condense`` is idempotent, so deferred items self-heal. Trade-off: a deferred item
        is scored THIS run on its truncated raw text, not its condensed form (acceptable); the cap
        exists so a backlog blowup can't eat the whole systemd timeout.

        ``concurrency`` defaults to the instance field (``CONDENSE_CONCURRENCY``).
        """
        self._reset_run_stats()
        concurrency = self.concurrency if concurrency is None else concurrency
        items = [it for it in store.list_items(limit=limit, for_model=True)
                 if should_condense(it, threshold=self.threshold, max_attempts=self.max_attempts)]
        if self.max_per_run > 0 and len(items) > self.max_per_run:
            self.last_deferred = len(items) - self.max_per_run
            items = items[:self.max_per_run]  # newest-first: freshest backlog wins, rest defers
        if not items:
            return 0
        self.last_attempted = len(items)
        n = 0
        if concurrency > 1 and len(items) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = {pool.submit(self.condense_item, it): it for it in items}
                for fut in as_completed(futs):
                    it = futs[fut]
                    try:
                        summary = fut.result()
                    except Exception as exc:
                        self._record_failure(exc)
                        self._record_item_failure(store, it, exc)
                        continue
                    if summary:
                        self._write(it, summary)
                        store.upsert_item(it)  # on the CALLING thread only (single-connection sqlite)
                        n += 1
        else:
            for it in items:
                try:
                    summary = self.condense_item(it)
                except Exception as exc:
                    self._record_failure(exc)
                    self._record_item_failure(store, it, exc)
                    continue
                if summary:
                    self._write(it, summary)
                    store.upsert_item(it)
                    n += 1
        return n
