"""X story grouping shared by bookmark ingest, save analysis and automatic project routing.

Retweets and replies group with their parent at ingest,
deterministically. A post's story keys are ``x:<id>`` for the post itself, the post it quotes,
its conversation root and the post it retweets. Posts whose keys overlap (directly or through a
chain) are one story. The story id is the anchor of the story's first member: a retweet anchors
on the original, a reply on its conversation root, and a quote or standalone post on itself
(its conversation id is its own id); the quote still joins the quoted post's story through the
quoted key. ``store.list_automatic_project_routes`` uses these same keys and this same
union-find, so one story yields one brief and one repo note.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Optional

KEY_PREFIX = "x:"


def _retweeted_id(thread: Mapping) -> Optional[str]:
    value = thread.get("retweeted_id")
    if value:
        return str(value)
    for ref in thread.get("referenced") or []:
        if isinstance(ref, Mapping) and ref.get("type") == "retweeted" and ref.get("id"):
            return str(ref["id"])
    return None


def x_story_keys(native_id: object, thread: Optional[Mapping]) -> frozenset[str]:
    """Overlap keys of one X post; empty only when the post has no id at all."""
    thread = thread if isinstance(thread, Mapping) else {}
    values = (
        native_id,
        thread.get("quoted_id"),
        thread.get("root_id"),
        _retweeted_id(thread),
    )
    return frozenset(f"{KEY_PREFIX}{value}" for value in values if value)


def x_story_anchor(native_id: object, thread: Optional[Mapping]) -> str:
    """Retweet -> original; reply -> conversation root; quote/standalone -> the post itself."""
    thread = thread if isinstance(thread, Mapping) else {}
    anchor = _retweeted_id(thread) or thread.get("root_id") or native_id
    return f"{KEY_PREFIX}{anchor}"


def story_components(key_sets: Sequence[Iterable[str]]) -> list[int]:
    """Union-find over overlapping key sets; each entry maps to the index of its story's first entry."""
    parent = list(range(len(key_sets)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    owner: dict[str, int] = {}
    for index, keys in enumerate(key_sets):
        for key in keys:
            if key not in owner:
                owner[key] = index
                continue
            a, b = find(owner[key]), find(index)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [find(index) for index in range(len(key_sets))]


def group_x_stories(
    posts: Sequence[tuple[str, object, Optional[Mapping]]],
) -> dict[str, str]:
    """``{item_id: story_id}`` for ``(item_id, native_id, thread)`` posts in precedence order.

    Callers pass the oldest post first; the story id is that first member's anchor, so the same
    set of posts always yields the same ids.
    """
    key_sets = [x_story_keys(native_id, thread) or {f"item:{item_id}"} for item_id, native_id, thread in posts]
    components = story_components(key_sets)
    return {
        item_id: x_story_anchor(posts[components[index]][1], posts[components[index]][2])
        for index, (item_id, _native_id, _thread) in enumerate(posts)
    }
