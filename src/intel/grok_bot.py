"""X search through your Grok Bot: trigger its search routine, then read the result it commits.

Your Grok Bot routine (template: examples/grok/x-search-routine.md) has a webhook trigger. One
authenticated POST starts one run; the routine searches X and commits
``x-search/<request_id>.json`` to your results repo. The webhook only confirms the run started,
so the caller polls the results repo for that file.

Nothing here retries a send: a second POST starts a second run on your Grok allowance. The
webhook key travels only in the Authorization header and never appears in errors or logs.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from . import results_repo
from .schema import IntelItem
from .store import ItemStore

RESULT_DIR = "x-search"
SOURCE, SOURCE_KIND = "x-search", "x_search"
POST_URL = re.compile(r"^https://(?:x|twitter)\.com/([A-Za-z0-9_]{1,15})/status/(\d+)")
SEND_TIMEOUT = 30
POLL_INTERVAL = 30
TITLE_CHARS = 90


class GrokBotError(RuntimeError):
    """The webhook refused the request, or the result never arrived or is malformed.

    ``may_have_started`` is True when a send failed in a way that does not rule out a run (no
    reply, a timeout, a server error, an unexpected reply): only a 4xx refusal or a request that
    was never sent means no run started.
    """

    def __init__(self, message: str, *, may_have_started: bool = False) -> None:
        super().__init__(message)
        self.may_have_started = may_have_started


def new_request_id(now: Optional[datetime] = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    return f"x-search-{stamp}-{secrets.token_hex(3)}"


def build_body(request_id: str, query: str, *, since_hours: Optional[int] = None,
               max_posts: Optional[int] = None) -> dict[str, Any]:
    if not query.strip():
        raise ValueError("an X search needs a query")
    body: dict[str, Any] = {"request_id": request_id, "kind": "x_search", "query": query.strip()}
    if since_hours:
        body["since_hours"] = int(since_hours)
    if max_posts:
        body["max_posts"] = int(max_posts)
    return body


def send(body: Mapping[str, Any], *, url: Optional[str] = None, key: Optional[str] = None,
         opener: Callable[..., Any] = urllib.request.urlopen) -> str:
    """POST once; return the run id. Raises GrokBotError on any refusal."""
    url = url or os.environ.get("GROK_WEBHOOK_URL", "").strip()
    key = key or os.environ.get("GROK_WEBHOOK_KEY", "").strip()
    if not url or not key:
        raise GrokBotError("GROK_WEBHOOK_URL / GROK_WEBHOOK_KEY are not set")
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with opener(request, timeout=SEND_TIMEOUT) as response:
            payload = json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raise GrokBotError(f"webhook refused: HTTP {exc.code}",
                           may_have_started=not 400 <= exc.code < 500) from exc
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, OSError) as exc:
        raise GrokBotError(f"webhook send failed: {type(exc).__name__}",
                           may_have_started=True) from exc
    if not isinstance(payload, dict) or not payload.get("success"):
        raise GrokBotError("webhook did not accept the run: "
                           + json.dumps(payload, ensure_ascii=False)[:300], may_have_started=True)
    return str(payload.get("runUuid") or "")


def fetch_result(request_id: str, *, repo: Path, ref: str) -> Optional[dict]:
    """The committed result, or None while it has not landed."""
    path = f"{RESULT_DIR}/{request_id}.json"
    results_repo.fetch(repo)
    text = results_repo.show(repo, ref, path)
    if text is None:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GrokBotError(f"{path} is not valid JSON") from exc
    if not isinstance(data, dict):
        raise GrokBotError(f"{path} is not a JSON object")
    return data


def validate_result(result: Mapping[str, Any], request_id: str) -> dict[str, Any]:
    """Keep only well-formed post entries; reject a result for another request."""
    if result.get("request_id") != request_id:
        raise GrokBotError("result request_id does not match")
    raw = result.get("posts") if isinstance(result.get("posts"), list) else []
    posts = [p for p in raw if isinstance(p, dict) and POST_URL.match(str(p.get("url") or ""))]
    notes = [str(n) for n in result.get("notes") or []] if isinstance(result.get("notes"), list) else []
    if len(raw) > len(posts):
        notes.append(f"{len(raw) - len(posts)} post(s) without a valid x.com status URL dropped")
    return {**result, "posts": posts, "notes": notes}


def wait_for_result(request_id: str, *, repo: Path, ref: str, timeout: float = 900,
                    interval: float = POLL_INTERVAL,
                    sleep: Callable[[float], None] = time.sleep,
                    clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    deadline = clock() + timeout
    while True:
        result = fetch_result(request_id, repo=repo, ref=ref)
        if result is not None:
            return validate_result(result, request_id)
        if clock() >= deadline:
            raise GrokBotError(f"no result for {request_id} after {int(timeout)}s; the run may "
                               "still finish later, so read it with --wait-only instead of resending")
        sleep(interval)


def _posted_at(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        stamp = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def post_items(result: Mapping[str, Any]) -> list[IntelItem]:
    """One raw ``x_search`` item per validated post, for the store and the next scoring pass."""
    items: list[IntelItem] = []
    for post in result.get("posts") or []:
        match = POST_URL.match(str(post.get("url") or ""))
        if match is None:
            continue
        handle = str(post.get("author_handle") or match.group(1)).lstrip("@")
        url = f"https://x.com/{match.group(1)}/status/{match.group(2)}"
        excerpt = " ".join(str(post.get("excerpt") or "").split())
        title = excerpt if len(excerpt) <= TITLE_CHARS else (
            excerpt[:TITLE_CHARS - 1].rsplit(" ", 1)[0] + "…")
        items.append(IntelItem(
            source=SOURCE,
            source_kind=SOURCE_KIND,
            native_id=match.group(2),
            title=title or f"X post by @{handle}",
            url=url,
            canonical_url=url,
            author=f"@{handle}",
            text=excerpt or None,
            published_at=_posted_at(post.get("posted_at")),
            provenance={"grok_x_search": {"request_id": result.get("request_id"),
                                          "query": result.get("query")}},
        ))
    return items


def ingest_posts(store: ItemStore, result: Mapping[str, Any]) -> int:
    """Store the result's posts as new items; an item already stored is left untouched."""
    new = 0
    for item in post_items(result):
        if store.get_item(item.id) is None:
            store.upsert_item(item)
            new += 1
    return new
