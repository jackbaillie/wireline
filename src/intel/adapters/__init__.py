"""Source adapters. One per lane (x-list, x-bookmark, ...; the feed lanes live in
``intel.sources``).

Each adapter reads a source and yields normalized IntelItems into the store. Adding a
lane means adding an adapter here — the store, schema, and downstream routing do not change.
"""

from .base import SourceAdapter

__all__ = ["SourceAdapter"]
