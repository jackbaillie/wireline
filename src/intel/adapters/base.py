"""SourceAdapter — the contract every lane implements.

A lane (RSS/HN/GitHub/Telegram sources, X lists, X bookmarks, manual saves) subclasses this and
implements ``fetch()``. The ``collect()`` method wraps a fetch in a logged collection run
and idempotently upserts the results, so every lane gets run-logging and dedupe for free.

Adapters are intentionally minimal here: ``fetch`` returns already-normalized IntelItems.
Source-specific fetching and enrichment live inside each adapter, keeping the store
and routing source-agnostic.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Iterable

from ..schema import IntelItem
from ..store import ItemStore

logger = logging.getLogger(__name__)


class SourceAdapter(ABC):
    """Base class for all source adapters."""

    #: short, stable lane name; must match an IntelItem.source value.
    name: str = ""

    def __init__(self, store: ItemStore) -> None:
        if not self.name:
            raise ValueError(f"{type(self).__name__} must set a class-level `name`")
        self.store = store

    @abstractmethod
    def fetch(self) -> Iterable[IntelItem]:
        """Fetch + normalize items from the source. Implemented per lane.

        Should yield/return already-normalized IntelItems. May raise on hard failure;
        ``collect()`` records the error against the run.
        """
        raise NotImplementedError

    def collect(self) -> tuple[int, int]:
        """Run one collection: log the run, fetch, idempotently upsert.

        Returns (new_count, updated_count). Failures are recorded on the run and re-raised.
        """
        run_id = self.store.start_run(self.name)
        try:
            items = list(self.fetch())
            new, updated = self.store.upsert_many(items)
            self.store.finish_run(
                run_id, items_seen=len(items), items_new=new, status="ok"
            )
            logger.info(
                "lane=%s collected seen=%d new=%d updated=%d",
                self.name, len(items), new, updated,
            )
            return new, updated
        except Exception as exc:  # noqa: BLE001 — recorded on run, then re-raised
            self.store.finish_run(run_id, status="error", error=repr(exc))
            logger.exception("lane=%s collection failed", self.name)
            raise
