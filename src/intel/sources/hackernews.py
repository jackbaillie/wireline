"""Hacker News lane.

Stories come from the Algolia HN Search API (hn.algolia.com, the search the HN site links to)
rather than Firebase ``topstories``: one request returns every story of the collection window
above the score floor, ranked by points, with score, comment count and time already in the hit.
Firebase needs one request per story and only sees what is on the front page at fetch time, so
a daily run misses stories that peaked and dropped off in between. The top comments still come
from the official Firebase API, because only its ``kids`` list is in HN's ranked order.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable
from urllib.parse import urlencode

from ..schema import IntelItem, plain_text
from .common import LaneAdapter, Unit, make_item, parse_date

ALGOLIA_SEARCH = "https://hn.algolia.com/api/v1/search"
FIREBASE_ITEM = "https://hacker-news.firebaseio.com/v0/item/{id}.json"
DISCUSSION = "https://news.ycombinator.com/item?id={id}"
_COMMENT_LIMIT = 500
_COMMENT_WORKERS = 8


class HackerNewsAdapter(LaneAdapter):
    name = "hackernews"

    def units(self) -> list[Unit]:
        return [("stories", self._stories)]

    def _stories(self) -> Iterable[IntelItem]:
        cfg = self.config
        query = urlencode({
            "tags": "story",
            "numericFilters": (
                f"created_at_i>{int(self.since.timestamp())},points>={int(cfg['min_score'])}"
            ),
            "hitsPerPage": int(cfg["max_items"]),
        })
        hits = self.client.get(f"{ALGOLIA_SEARCH}?{query}", accept="application/json").json()
        hits = [
            hit for hit in hits.get("hits") or []
            if str(hit.get("objectID") or "").isdigit() and hit.get("title")
        ]
        # Comments are the slow part (1 + top_comments requests per story): fetch them for all
        # stories at once on a small pool; map() keeps the stories' order.
        with ThreadPoolExecutor(max_workers=_COMMENT_WORKERS) as pool:
            all_comments = list(pool.map(
                lambda hit: self._comments(str(hit["objectID"])) if hit.get("num_comments") else [],
                hits,
            ))
        items = []
        for hit, comments in zip(hits, all_comments):
            story_id = str(hit["objectID"])
            discussion = DISCUSSION.format(id=story_id)
            parts = [hit.get("story_text") or ""]
            if comments:
                parts.append("--- Top comments ---")
                parts.extend(f"[{by}]: {text}" for by, text in comments)
            items.append(make_item(
                self.name,
                native_id=story_id,
                title=hit["title"],
                url=hit.get("url") or discussion,
                captured_at=self.now,
                author=hit.get("author"),
                published_at=parse_date(hit.get("created_at_i")),
                text="\n\n".join(p for p in parts if p),
                metadata={
                    "score": hit.get("points") or 0,
                    "descendants": hit.get("num_comments") or 0,
                    "discussion_url": discussion,
                    "comment_count": len(comments),
                },
            ))
        return items

    def _comments(self, story_id: str) -> list[tuple[str, str]]:
        """Top-ranked live comments as (author, plain text). Best effort: a failure costs only
        the comments, never the story."""
        limit = int(self.config["top_comments"])
        if limit <= 0:
            return []
        try:
            story = self.client.get(FIREBASE_ITEM.format(id=story_id)).json() or {}
            out = []
            for kid in (story.get("kids") or [])[:limit]:
                c: dict[str, Any] = self.client.get(FIREBASE_ITEM.format(id=int(kid))).json() or {}
                if c.get("deleted") or c.get("dead") or not c.get("text"):
                    continue
                text = plain_text(c["text"]) or ""
                if len(text) > _COMMENT_LIMIT:
                    text = text[: _COMMENT_LIMIT - 1] + "…"
                out.append((c.get("by") or "anon", text))
            return out
        except Exception:  # noqa: BLE001 - comments are optional context
            return []
