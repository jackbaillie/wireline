"""Personal intelligence stack — normalized item backbone.

This package is the durable foundation described in docs/ARCHITECTURE.md:

- schema.py   : the normalized IntelItem contract every source adapter emits.
- store.py    : SQLite item store with idempotent upsert + collection-run logging.
- adapters/   : source-adapter interface; one adapter per lane (x-list, x-bookmark, ...).
- sources/    : the built-in source lanes (RSS/Atom, Hacker News, GitHub, Telegram).

Dependency-free (stdlib only) on purpose so it runs under system python3 without an env.
"""

from .schema import IntelItem, make_item_id
from .store import ItemStore

__all__ = ["IntelItem", "make_item_id", "ItemStore"]
