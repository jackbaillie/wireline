"""twitterapi.io X-list and user-timeline transports mapped to official X API v2 payloads.

Only curated-list and dedicated user-timeline reads use this module. Bookmarks, following, reply
folders, enrichment, and every write path remain on the official API/xurl transport.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any, Optional

_LIST_TIMELINE_URL = "https://api.twitterapi.io/twitter/list/tweets_timeline"
_SEARCH_URL = "https://api.twitterapi.io/twitter/tweet/advanced_search"
_LIST_TWEETS_URL = "https://api.twitterapi.io/twitter/list/tweets"
_THREAD_CONTEXT_URL = "https://api.twitterapi.io/twitter/tweet/thread_context"
# twitterapi.io bills $0.00015 per returned tweet with a $0.00015 minimum per request.
PRICE_PER_TWEET = 0.00015

# twitterapi.io free tier enforces one request per 5 seconds (it answers 429 otherwise). Pace
# every call through one module-wide gate; paid tiers can lower/disable via
# TWITTERAPI_IO_MIN_INTERVAL (seconds; 0 = no pacing). One retry on 429 after the interval.
_PACE_LOCK = threading.Lock()
_LAST_CALL = 0.0


def _min_interval() -> float:
    raw = (os.environ.get("TWITTERAPI_IO_MIN_INTERVAL") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else 5.2
    except ValueError:
        return 5.2


def _pace(*, sleep=time.sleep, clock=time.monotonic) -> None:
    """Block until at least the configured interval has passed since the previous gateway call."""
    global _LAST_CALL
    interval = _min_interval()
    if interval <= 0:
        return
    with _PACE_LOCK:
        wait = _LAST_CALL + interval - clock()
        if wait > 0:
            sleep(wait)
        _LAST_CALL = clock()

_TWEET_METRICS = {
    "likeCount": "like_count",
    "retweetCount": "retweet_count",
    "replyCount": "reply_count",
    "quoteCount": "quote_count",
    "viewCount": "impression_count",
    "bookmarkCount": "bookmark_count",
}
_USER_METRICS = {
    "followers": "followers_count",
    "following": "following_count",
    "statusesCount": "tweet_count",
    "favouritesCount": "like_count",
    "mediaCount": "media_count",
}


def _created_at_iso(value: Any) -> Optional[str]:
    """Convert twitterapi.io's documented Twitter timestamp to an ISO-8601 string."""
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return parsed.isoformat()


def _mapped_metrics(source: dict[str, Any], fields: dict[str, str]) -> dict[str, Any]:
    return {
        target: source[source_key]
        for source_key, target in fields.items()
        if source_key in source and source[source_key] is not None
    }


def _mapped_urls(tweet: dict[str, Any]) -> list[dict[str, Any]]:
    source_urls = (tweet.get("entities") or {}).get("urls") or []
    urls: list[dict[str, Any]] = []
    for source in source_urls:
        if not isinstance(source, dict):
            continue
        mapped = {
            key: source[key]
            for key in ("url", "expanded_url", "display_url")
            if key in source and source[key] is not None
        }
        indices = source.get("indices")
        if isinstance(indices, list) and len(indices) == 2:
            mapped["start"], mapped["end"] = indices
        if mapped:
            urls.append(mapped)
    return urls


def _reference(source: Any, reference_type: str) -> Optional[dict[str, str]]:
    if not isinstance(source, dict) or source.get("id") in (None, ""):
        return None
    return {"type": reference_type, "id": str(source["id"])}


def map_tweet_to_v2(tweet: dict[str, Any]) -> dict[str, Any]:
    """Purely map one documented twitterapi.io ``Tweet`` object to an X API v2 tweet."""
    mapped: dict[str, Any] = {}
    if tweet.get("id") not in (None, ""):
        mapped["id"] = str(tweet["id"])
    if "text" in tweet and tweet["text"] is not None:
        # The list-timeline schema exposes one text field; it is the endpoint's full tweet text.
        mapped["text"] = tweet["text"]

    created_at = _created_at_iso(tweet.get("createdAt"))
    if created_at:
        mapped["created_at"] = created_at

    author = tweet.get("author")
    if isinstance(author, dict) and author.get("id") not in (None, ""):
        mapped["author_id"] = str(author["id"])

    metrics = _mapped_metrics(tweet, _TWEET_METRICS)
    if metrics:
        mapped["public_metrics"] = metrics

    urls = _mapped_urls(tweet)
    if urls:
        mapped["entities"] = {"urls": urls}

    if tweet.get("conversationId") not in (None, ""):
        mapped["conversation_id"] = str(tweet["conversationId"])

    references: list[dict[str, str]] = []
    if tweet.get("inReplyToId") not in (None, ""):
        references.append({"type": "replied_to", "id": str(tweet["inReplyToId"])})
    for source_key, reference_type in (
        ("quoted_tweet", "quoted"),
        ("retweeted_tweet", "retweeted"),
    ):
        reference = _reference(tweet.get(source_key), reference_type)
        if reference:
            references.append(reference)
    if references:
        mapped["referenced_tweets"] = references

    return mapped


def _map_user(author: Any) -> Optional[dict[str, Any]]:
    if not isinstance(author, dict) or author.get("id") in (None, ""):
        return None
    mapped: dict[str, Any] = {"id": str(author["id"])}
    for source_key, target in (("userName", "username"), ("name", "name")):
        if source_key in author and author[source_key] is not None:
            mapped[target] = author[source_key]
    metrics = _mapped_metrics(author, _USER_METRICS)
    if metrics:
        mapped["public_metrics"] = metrics
    return mapped


def map_list_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Purely map a documented list-timeline response, including nested tweet/user expansions."""
    users: dict[str, dict[str, Any]] = {}
    included_tweets: dict[str, dict[str, Any]] = {}
    visited_references: set[str] = set()

    def collect_user(tweet: dict[str, Any]) -> None:
        user = _map_user(tweet.get("author"))
        if user:
            users[user["id"]] = user

    def collect_reference(tweet: Any) -> None:
        if not isinstance(tweet, dict) or tweet.get("id") in (None, ""):
            return
        tweet_id = str(tweet["id"])
        if tweet_id in visited_references:
            return
        visited_references.add(tweet_id)
        included_tweets[tweet_id] = map_tweet_to_v2(tweet)
        collect_user(tweet)
        collect_reference(tweet.get("quoted_tweet"))
        collect_reference(tweet.get("retweeted_tweet"))

    data: list[dict[str, Any]] = []
    for tweet in payload.get("tweets") or []:
        if not isinstance(tweet, dict):
            continue
        data.append(map_tweet_to_v2(tweet))
        collect_user(tweet)
        collect_reference(tweet.get("quoted_tweet"))
        collect_reference(tweet.get("retweeted_tweet"))

    meta: dict[str, Any] = {}
    next_cursor = payload.get("next_cursor")
    if payload.get("has_next_page") and next_cursor not in (None, ""):
        meta["next_token"] = str(next_cursor)

    return {
        "data": data,
        "includes": {
            "users": list(users.values()),
            "tweets": list(included_tweets.values()),
            "media": [],
        },
        "meta": meta,
    }


def _response_error(payload: dict[str, Any]) -> Optional[str]:
    if "error" not in payload:
        return None
    detail = {key: payload[key] for key in ("error", "message") if key in payload}
    return json.dumps(detail, ensure_ascii=False)


def _paced_request(
    request,
    opener,
    *,
    timeout: int,
    endpoint: str = "list timeline",
) -> tuple[bytes, int]:
    """One paced HTTP round-trip; a 429 (free-tier QPS) waits one interval and retries ONCE."""
    for attempt in (1, 2):
        _pace()
        try:
            with opener(request, timeout=timeout) as response:
                return response.read(), getattr(response, "status", 200) or 200
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace").strip()[:300]
            if exc.code == 429 and attempt == 1:
                continue
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"twitterapi.io {endpoint} failed (HTTP {exc.code}){suffix}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"twitterapi.io {endpoint} transport failed: {exc}") from exc
    raise RuntimeError(f"twitterapi.io {endpoint} failed: unreachable retry state")


def fetch_list_page(
    list_id: str,
    *,
    cursor: Optional[str] = None,
    timeout: int = 60,
    _urlopen=None,
) -> dict[str, Any]:
    """GET one twitterapi.io list-timeline page and return an official-v2-shaped payload.

    The documented endpoint accepts ``listId`` and an optional ``cursor``; it exposes no page-size
    parameter. HTTP failures, transport failures, malformed JSON, and documented error bodies all
    raise ``RuntimeError``. There is deliberately no fallback to xurl.
    """
    list_id = str(list_id).strip()
    if not list_id:
        raise ValueError("twitterapi.io list timeline requires a list id")
    api_key = (os.environ.get("TWITTERAPI_IO_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("twitterapi.io list timeline failed: TWITTERAPI_IO_KEY is not set")

    params = {"listId": list_id}
    if cursor not in (None, ""):
        params["cursor"] = str(cursor)
    request = urllib.request.Request(
        f"{_LIST_TIMELINE_URL}?{urllib.parse.urlencode(params)}",
        headers={"x-api-key": api_key, "Accept": "application/json"},
    )
    opener = _urlopen or urllib.request.urlopen
    raw, status = _paced_request(request, opener, timeout=timeout)

    if not 200 <= status < 300:
        detail = raw.decode("utf-8", "replace").strip()[:300]
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"twitterapi.io list timeline failed (HTTP {status}){suffix}")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"twitterapi.io list timeline returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("twitterapi.io list timeline returned a non-object response")
    error = _response_error(payload)
    if error:
        raise RuntimeError(f"twitterapi.io list timeline API error: {error[:300]}")
    if not isinstance(payload.get("tweets"), list):
        raise RuntimeError("twitterapi.io list timeline response is missing the tweets array")
    # Some lists omit has_next_page/next_cursor entirely (seen on a
    # terminal/thin page). Absent or null pagination metadata means "no further page"; only a
    # present-but-contradictory shape (another page claimed, no cursor) is an error.
    if payload.get("has_next_page") not in (None, True, False):
        raise RuntimeError("twitterapi.io list timeline has_next_page is not a boolean")
    if payload.get("next_cursor") is not None and not isinstance(payload["next_cursor"], str):
        raise RuntimeError("twitterapi.io list timeline next_cursor is not a string")
    if payload.get("has_next_page") and not payload.get("next_cursor"):
        raise RuntimeError(
            "twitterapi.io list timeline response has another page but no next_cursor"
        )
    return map_list_payload(payload)


def search_tweets(
    query: str,
    *,
    query_type: str = "Latest",
    cursor: Optional[str] = None,
    timeout: int = 60,
    _urlopen=None,
) -> dict[str, Any]:
    """GET one twitterapi.io advanced-search page and return an official-v2-shaped payload.

    ``query`` is X search syntax. Verified: ``from:<handle>``, ``OR`` and
    ``since_time:<unix_seconds>`` / ``until_time:`` all work, and tweets come back TOP-LEVEL under
    ``tweets`` (like the list timeline, unlike ``user/last_tweets``). Do NOT use ``since:``/``until:``
    date forms — the API reference explicitly says they are unsupported.

    This is the right endpoint for watching one account incrementally. Billing is $0.00015 per tweet
    returned with a $0.00015 minimum per request, so a ``since_time`` window that matches the poll
    interval makes a quiet poll cost the floor instead of re-charging for the same recent tweets.
    ``user/last_tweets`` is deliberately NOT used here: its own API reference warns "If you only need
    to fetch the latest tweets from a single user very frequently, do not use this API—it will cost
    you a lot."

    HTTP failures, transport failures, malformed JSON, and documented error bodies all raise
    ``RuntimeError``. There is deliberately no fallback to xurl.
    """
    query = str(query).strip()
    if not query:
        raise ValueError("twitterapi.io search requires a query")
    api_key = (os.environ.get("TWITTERAPI_IO_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("twitterapi.io search failed: TWITTERAPI_IO_KEY is not set")

    params = {"query": query, "queryType": query_type}
    if cursor not in (None, ""):
        params["cursor"] = str(cursor)
    request = urllib.request.Request(
        f"{_SEARCH_URL}?{urllib.parse.urlencode(params)}",
        headers={"x-api-key": api_key, "Accept": "application/json"},
    )
    opener = _urlopen or urllib.request.urlopen
    raw, status = _paced_request(request, opener, timeout=timeout, endpoint="search")

    if not 200 <= status < 300:
        detail = raw.decode("utf-8", "replace").strip()[:300]
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"twitterapi.io search failed (HTTP {status}){suffix}")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"twitterapi.io search returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("twitterapi.io search returned a non-object response")
    error = _response_error(payload)
    if error:
        raise RuntimeError(f"twitterapi.io search API error: {error[:300]}")
    if not isinstance(payload.get("tweets"), list):
        raise RuntimeError("twitterapi.io search response is missing the tweets array")
    if payload.get("has_next_page") not in (None, True, False):
        raise RuntimeError("twitterapi.io search has_next_page is not a boolean")
    if payload.get("next_cursor") is not None and not isinstance(payload["next_cursor"], str):
        raise RuntimeError("twitterapi.io search next_cursor is not a string")
    return map_list_payload(payload)


def fetch_list_tweets(
    list_id: str,
    *,
    since_time: Optional[int] = None,
    until_time: Optional[int] = None,
    include_replies: Optional[bool] = None,
    cursor: Optional[str] = None,
    timeout: int = 60,
    _urlopen=None,
) -> dict[str, Any]:
    """GET one INCREMENTAL list page and return an official-v2-shaped payload.

    This is ``/twitter/list/tweets``, a DISTINCT endpoint from ``/twitter/list/tweets_timeline``
    (which ``fetch_list_page`` uses). The docs do not call either a successor and neither is
    deprecated; the difference that matters is that THIS one accepts Unix-second bounds, so a run can
    ask only for tweets it does not already hold. ``tweets_timeline`` has no time filter, so a
    scheduled run re-buys much of what it already fetched.

    ``since_time`` is documented as INCLUSIVE ("On or after"), so callers must overlap the boundary
    and de-duplicate locally by tweet id — which the store's upsert already does.

    ``has_next_page`` signals cursor continuation, not whether the requested time window
    has been exhausted. A caller should also stop on an empty page or when tweets fall before
    ``since_time``.
    """
    list_id = str(list_id).strip()
    if not list_id:
        raise ValueError("twitterapi.io list tweets requires a list id")
    api_key = (os.environ.get("TWITTERAPI_IO_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("twitterapi.io list tweets failed: TWITTERAPI_IO_KEY is not set")

    params: dict[str, str] = {"listId": list_id}
    if since_time is not None:
        params["sinceTime"] = str(int(since_time))
    if until_time is not None:
        params["untilTime"] = str(int(until_time))
    if include_replies is not None:
        params["includeReplies"] = "true" if include_replies else "false"
    if cursor not in (None, ""):
        params["cursor"] = str(cursor)
    request = urllib.request.Request(
        f"{_LIST_TWEETS_URL}?{urllib.parse.urlencode(params)}",
        headers={"x-api-key": api_key, "Accept": "application/json"},
    )
    opener = _urlopen or urllib.request.urlopen
    raw, status = _paced_request(request, opener, timeout=timeout, endpoint="list tweets")

    if not 200 <= status < 300:
        detail = raw.decode("utf-8", "replace").strip()[:300]
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"twitterapi.io list tweets failed (HTTP {status}){suffix}")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"twitterapi.io list tweets returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("twitterapi.io list tweets returned a non-object response")
    error = _response_error(payload)
    if error:
        raise RuntimeError(f"twitterapi.io list tweets API error: {error[:300]}")
    if not isinstance(payload.get("tweets"), list):
        raise RuntimeError("twitterapi.io list tweets response is missing the tweets array")
    if any(not isinstance(tweet, dict) or tweet.get("id") in (None, "")
           for tweet in payload["tweets"]):
        raise RuntimeError("twitterapi.io list tweets contains a malformed tweet")
    if payload.get("has_next_page") is not None and type(payload["has_next_page"]) is not bool:
        raise RuntimeError("twitterapi.io list tweets has_next_page is not a boolean")
    if payload.get("next_cursor") is not None and not isinstance(payload["next_cursor"], str):
        raise RuntimeError("twitterapi.io list tweets next_cursor is not a string")
    if payload["tweets"] and payload.get("has_next_page") is None:
        raise RuntimeError("twitterapi.io list tweets is missing continuation metadata")
    if payload["tweets"] and payload.get("has_next_page") and not (
        payload.get("next_cursor") or ""
    ).strip():
        raise RuntimeError("twitterapi.io list tweets has_next_page without a continuation cursor")
    return map_list_payload(payload)


def fetch_thread_context(
    tweet_id: str,
    *,
    max_pages: int = 3,
    timeout: int = 60,
    _urlopen=None,
) -> list[dict[str, Any]]:
    """GET ``/twitter/tweet/thread_context`` pages and return the v2-mapped tweets, de-duplicated.

    The endpoint returns the tweets the target replies to (all the way up), the target itself and
    the direct replies below it, one level only. Later pages hold more direct replies.
    ``has_next_page`` can be true on a final page, so paging stops on an empty or all-seen page,
    a missing cursor or ``max_pages``. Any HTTP/transport/shape/API error raises ``RuntimeError``;
    the caller decides whether that is fatal.
    """
    tweet_id = str(tweet_id).strip()
    if not tweet_id:
        raise ValueError("twitterapi.io thread context requires a tweet id")
    api_key = (os.environ.get("TWITTERAPI_IO_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("twitterapi.io thread context failed: TWITTERAPI_IO_KEY is not set")
    opener = _urlopen or urllib.request.urlopen
    tweets: dict[str, dict[str, Any]] = {}
    cursor: Optional[str] = None
    for _ in range(max(1, max_pages)):
        params = {"tweetId": tweet_id}
        if cursor:
            params["cursor"] = cursor
        request = urllib.request.Request(
            f"{_THREAD_CONTEXT_URL}?{urllib.parse.urlencode(params)}",
            headers={"x-api-key": api_key, "Accept": "application/json"},
        )
        raw, status = _paced_request(request, opener, timeout=timeout, endpoint="thread context")
        if not 200 <= status < 300:
            detail = raw.decode("utf-8", "replace").strip()[:300]
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"twitterapi.io thread context failed (HTTP {status}){suffix}")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"twitterapi.io thread context returned invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("twitterapi.io thread context returned a non-object response")
        error = _response_error(payload)
        if error or payload.get("status") not in (None, "success"):
            detail = error or json.dumps(
                {key: payload.get(key) for key in ("status", "msg", "message")}, ensure_ascii=False)
            raise RuntimeError(f"twitterapi.io thread context API error: {detail[:300]}")
        if not isinstance(payload.get("tweets"), list):
            raise RuntimeError("twitterapi.io thread context response is missing the tweets array")
        fresh = 0
        for tweet in payload["tweets"]:
            if not isinstance(tweet, dict) or tweet.get("id") in (None, ""):
                continue
            if str(tweet["id"]) not in tweets:
                tweets[str(tweet["id"])] = map_tweet_to_v2(tweet)
                fresh += 1
        cursor = payload.get("next_cursor") if isinstance(payload.get("next_cursor"), str) else None
        if not fresh or payload.get("has_next_page") is not True or not cursor:
            break
    return list(tweets.values())
