"""Wireline item tags: one controlled vocabulary (``intel.vocabulary``, ``tags`` section).

Items take up to ``MAX_TAGS`` tags from this list. Model output is never trusted to invent a
tag: unknown values are dropped, never fatal.
"""

from __future__ import annotations

from .vocabulary import VOCABULARY

TAG_VOCABULARY: tuple[str, ...] = tuple(tag.slug for tag in VOCABULARY.tags)
MAX_TAGS = 4
_VOCABULARY = frozenset(TAG_VOCABULARY)


def normalize_tags(raw: object) -> list[str]:
    """At most ``MAX_TAGS`` known tags in model order; anything malformed yields fewer, never an error."""
    if not isinstance(raw, list):
        return []
    tags: list[str] = []
    for value in raw:
        if not isinstance(value, str):
            continue
        tag = value.strip().lower().replace("_", "-").replace(" ", "-")
        if tag in _VOCABULARY and tag not in tags:
            tags.append(tag)
        if len(tags) == MAX_TAGS:
            break
    return tags
