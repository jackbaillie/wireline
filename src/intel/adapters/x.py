"""X (Twitter) adapter: xurl OAuth fetch -> Smaug-style enrich -> IntelItem.

Two lanes share one implementation: **bookmarks** (intentional saves) and **following**
(home reverse-chronological timeline). Both fetch via the official API through ``xurl`` (OAuth
cached at ~/.xurl) — never a scraper. We use the raw v2 endpoints with expansions so a single
call returns referenced tweets (quote/reply context), media, and expanded URLs.

Pipeline per lane: resolve the authed user id -> fetch with expansions -> ``map_tweet`` ->
``enrich_item`` (only for tweets we haven't already enriched) -> store. The store's merge keeps
downstream state, so re-fetching a known bookmark won't re-scrape or re-post it.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from ..enrich import x_enrich
from ..schema import IntelItem, make_item_id, utcnow
from ..store import ItemStore
from .base import SourceAdapter

logger = logging.getLogger(__name__)

# tweet/user/media field sets requested so enrichment has everything in one round-trip
_TWEET_FIELDS = "created_at,entities,referenced_tweets,conversation_id,note_tweet,public_metrics,article,attachments"
_EXPANSIONS = (
    "author_id,referenced_tweets.id,referenced_tweets.id.author_id,attachments.media_keys,"
    "referenced_tweets.id.attachments.media_keys"
)
_USER_FIELDS = "username,name,public_metrics"
_MEDIA_FIELDS = "url,preview_image_url,type"


def _midnight_utc_iso() -> str:
    now = utcnow()
    return now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()


def backup_credentials(src: Optional[str] = None, dst: Optional[str] = None) -> bool:
    """Snapshot the xurl OAuth store to a ``.bak`` sibling (last-known-good).

    Called only after a *successful* authed call, so the backup is always a working
    token. A no-op when the source is missing/empty (so a wiped ``~/.xurl`` can never
    clobber a good backup) or unchanged. Returns True iff a backup was written.
    """
    src = src or os.path.expanduser(os.environ.get("XURL_CREDS_PATH", "~/.xurl"))
    dst = dst or src + ".bak"
    try:
        if not os.path.isfile(src) or os.path.getsize(src) == 0:
            return False
        if os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(src):
            with open(src, "rb") as a, open(dst, "rb") as b:
                if a.read() == b.read():
                    return False
        shutil.copy2(src, dst)
        return True
    except OSError as exc:  # backup is best-effort; never break a fetch over it
        logger.warning("xurl credential backup failed: %r", exc)
        return False


def run_xurl(path: str, *, timeout: int = 60) -> dict[str, Any]:
    """Invoke ``xurl <path>`` and parse JSON. Raises on non-zero exit or API ``errors``."""
    proc = subprocess.run(
        ["xurl", path], capture_output=True, text=True, timeout=timeout
    )
    if proc.returncode != 0:
        # xurl writes its API error body (e.g. a 401 JSON) to STDOUT, not stderr — prefer
        # whichever is non-empty so the real cause is legible in logs (an empty stderr can mask
        # a full auth outage as an ordinary rate limit).
        detail = (proc.stderr.strip() or proc.stdout.strip())[:300]
        hint = ""
        if "401" in detail or "unauthorized" in detail.lower() or "no apps" in detail.lower():
            hint = " — xurl auth is broken; re-run `xurl auth oauth2` or restore ~/.xurl.bak"
        raise RuntimeError(f"xurl failed ({proc.returncode}): {detail}{hint}")
    data = json.loads(proc.stdout)
    if isinstance(data, dict) and data.get("errors") and "data" not in data:
        raise RuntimeError(f"xurl API error: {json.dumps(data['errors'])[:300]}")
    return data


def resolve_user_id() -> str:
    """Numeric id of the OAuth-authed user (needed for the user-scoped v2 endpoints)."""
    data = run_xurl("/2/users/me")
    backup_credentials()  # a successful whoami proves the creds are good -> snapshot them
    return str(data["data"]["id"])


# --- saved-post thread context (twitterapi.io) ------------------------------------------------
# A save is often a thread teaser whose content sits in the author's follow-up posts. One
# ``thread_context`` page gives the save's ancestors and its top direct replies (one level only);
# when the author has posts there besides the save, one ``advanced_search`` for the author's posts
# in the conversation recovers the whole self-thread. Fetched once per save, never per collect run.
AUTHOR_SEARCH_PAGES = 3


def thread_fetch_enabled() -> bool:
    """``X_BOOKMARK_THREADS`` (default on) and a twitterapi.io key."""
    return (os.environ.get("X_BOOKMARK_THREADS", "1") == "1"
            and bool((os.environ.get("TWITTERAPI_IO_KEY") or "").strip()))


def thread_fetched(enrichment: dict[str, Any]) -> bool:
    """True once a thread-context fetch succeeded for the save (the stored marker)."""
    return bool((enrichment.get("thread") or {}).get("context_fetched_at"))


def in_conversation(enrichment: dict[str, Any]) -> bool:
    """The save is a reply, or has replies of its own (``public_metrics.reply_count``)."""
    thread = enrichment.get("thread") or {}
    try:
        replies = int((enrichment.get("metrics") or {}).get("reply_count") or 0)
    except (TypeError, ValueError):
        replies = 0
    return bool(thread.get("parent_id")) or replies > 0


def fetch_save_thread(saved_id: str, *, author: Optional[str], author_id: Optional[str] = None,
                      conversation_id: Optional[str] = None) -> dict[str, Any]:
    """Fetch one save's thread context. Raises on any API error; the caller decides.

    Returns ``author_thread`` (the author's own posts around the save), ``replies`` (top five
    other-author replies by likes), ``fetched_at``, and ``tweets_returned``/``calls`` for cost."""
    from .. import x_gateway

    saved_id = str(saved_id)
    tweets = x_gateway.fetch_thread_context(saved_id, max_pages=1)
    returned, calls = len(tweets), 1
    saved = next((t for t in tweets if t.get("id") == saved_id), {})
    author_id = saved.get("author_id") or author_id
    conversation_id = saved.get("conversation_id") or conversation_id
    if not author_id:
        raise RuntimeError(f"thread context for {saved_id} did not include the saved post's author")
    handle = (author or "").lstrip("@").strip()
    if handle and conversation_id and any(
            t.get("author_id") == author_id and t.get("id") != saved_id for t in tweets):
        known = {t.get("id") for t in tweets}
        cursor: Optional[str] = None
        for _ in range(AUTHOR_SEARCH_PAGES):
            page = x_gateway.search_tweets(f"conversation_id:{conversation_id} from:{handle}",
                                           cursor=cursor)
            calls += 1
            data = page.get("data") or []
            returned += len(data)
            fresh = [t for t in data if t.get("id") not in known]
            known.update(t.get("id") for t in fresh)
            tweets.extend(fresh)
            cursor = (page.get("meta") or {}).get("next_token")
            if not fresh or not cursor:
                break
    return {
        "author_thread": x_enrich.author_thread(tweets, saved_id=saved_id, author_id=author_id),
        "replies": x_enrich.top_replies(tweets, saved_id=saved_id, author_id=author_id),
        "fetched_at": utcnow().isoformat(),
        "tweets_returned": returned,
        "calls": calls,
    }


def plan_list_budget(
    specs: list[tuple[str, Optional[str], float]],
    *,
    run_cap: int,
    day_seen: int,
    day_cap: int,
) -> list[tuple[str, Optional[str], int]]:
    """Split ONE global per-run budget across weighted X-list specs — one total budget, not per
    list, with some lists polled more. ``specs`` = ``[(list_id, label, weight)]``.

    Heaviest weight first; split the effective run/day remainder by weight (min 1 while budget
    remains). Reserve a first opportunity for lighter lists when there is room, including when the
    daily remainder is smaller than run_cap. Returns ``[(list_id, label, alloc)]`` in fetch order — capped
    so the sum never exceeds ``run_cap`` OR the day's remaining ``day_cap - day_seen``. Empty when the
    global daily cap is already spent. Pure (no I/O) so the split is unit-tested."""
    budget = max(0, min(run_cap, day_cap - day_seen))
    if budget <= 0 or not specs:
        return []
    total_w = sum(max(w, 0.0) for _, _, w in specs) or 1.0
    available = budget
    ordered = sorted(specs, key=lambda s: s[2], reverse=True)
    plan: list[tuple[str, Optional[str], int]] = []
    for index, (lid, label, weight) in enumerate(ordered):
        if budget <= 0:
            break
        reserved = min(len(ordered) - index - 1, budget - 1)
        alloc = min(max(1, round(available * max(weight, 0.0) / total_w)), budget - reserved)
        plan.append((lid, label, alloc))
        budget -= alloc
    return plan


def list_saturation_warning(
    label: Optional[str], *, new: int, alloc: int, pending: bool = False,
) -> Optional[str]:
    """Warn by public label; unfinished windows matter even when every row was a duplicate."""
    if pending:
        return f"x-list:{label or 'unlabelled'} retained backlog: incomplete window (new={new} alloc={alloc})"
    if alloc <= 0 or new < alloc:
        return None
    return f"x-list:{label or 'unlabelled'} saturated new={new} alloc={alloc}"


def _parse_created_at(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def map_tweet(
    tweet: dict[str, Any],
    users_by_id: dict[str, dict],
    *,
    source: str,
    source_kind: str,
    route: list[str],
) -> Optional[IntelItem]:
    """Map one v2 tweet object to an IntelItem (no network). None if unusable."""
    tid = tweet.get("id")
    if not tid:
        return None
    author = users_by_id.get(str(tweet.get("author_id")), {})
    username = author.get("username")
    url = f"https://x.com/{username}/status/{tid}" if username else f"https://x.com/i/status/{tid}"
    body = x_enrich.tweet_text(tweet)
    # title: drop noisy t.co tokens; fall back to an attached X article's title, then a stub
    cleaned = " ".join(w for w in body.split() if not w.startswith("https://t.co/"))
    article_title = (tweet.get("article") or {}).get("title")
    title = (cleaned or article_title or "(tweet)")[:120]
    # native X Article: fold the full body into the item text (title computed above stays short) so
    # the scorer, condense pass, and brief engine judge the article itself, not just its headline.
    art_body = x_enrich.article_body(tweet)
    if art_body and art_body not in body:
        body = f"{body}\n\n{art_body}".strip()
    # capture tweet + author reach up front so any non-enriching fetch has them regardless of the
    # enrichment pass — additive; enrich_item may overwrite metrics identically.
    metrics = tweet.get("public_metrics") or {}
    followers = (author.get("public_metrics") or {}).get("followers_count")
    return IntelItem(
        source=source,
        source_kind=source_kind,
        native_id=str(tid),
        title=title,
        url=url,
        canonical_url=url,
        author=f"@{username}" if username else None,
        published_at=_parse_created_at(tweet.get("created_at")),
        captured_at=utcnow(),
        text=body,
        route=route,
        enrichment={"metrics": dict(metrics)} if metrics else {},
        provenance={"fetch_method": "xurl", "author_name": author.get("name"),
                    "author_followers": followers},
        status="raw",
    )


def _index(items: list[dict], key: str) -> dict[str, dict]:
    return {str(d[key]): d for d in items if d.get(key) is not None}


class _XAdapter(SourceAdapter):
    """Shared fetch/enrich logic; subclasses set ``name``, ``source_kind``, ``route``, endpoint."""

    source_kind: str = ""
    route: list[str] = []
    fetch_threads: bool = False  # saves-only: the author's thread + top replies, once per save
    needs_user: bool = True      # False for list lanes (keyed on a list id, no /2/users/me lookup)

    max_articles_env = "X_MAX_ARTICLES"
    article_max_chars_env = "X_ARTICLE_MAX_CHARS"
    default_max_articles = 2
    default_article_max_chars = 4000

    def __init__(
        self,
        store: ItemStore,
        *,
        max_results: Optional[int] = None,
        daily_cap: Optional[int] = None,
        user_id: Optional[str] = None,
        do_enrich: bool = True,
        do_scrape: bool = True,
        max_articles: Optional[int] = None,
        article_max_chars: Optional[int] = None,
        summarize=None,
    ) -> None:
        super().__init__(store)
        self.max_results = max_results or int(os.environ.get("X_MAX_RESULTS", "50"))
        self.daily_cap = daily_cap if daily_cap is not None else int(os.environ.get("X_DAILY_CAP", "100"))
        self._user_id = user_id
        self._run = run_xurl
        self.do_enrich = do_enrich
        self.do_scrape = do_scrape
        self.summarize = summarize
        self.github_token = os.environ.get("GITHUB_TOKEN") or None
        self.max_articles = (
            max_articles
            if max_articles is not None
            else int(os.environ.get(self.max_articles_env, str(self.default_max_articles)))
        )
        self.article_max_chars = (
            article_max_chars
            if article_max_chars is not None
            else int(os.environ.get(self.article_max_chars_env, str(self.default_article_max_chars)))
        )

    def _scrape_current(self, existing) -> bool:
        """True when stored enrichment already satisfies this adapter's scrape budget."""
        if not self.do_scrape:
            return True
        if not existing.enrichment.get("scraped"):
            return False
        limits = existing.enrichment.get("scrape_limits")
        # Old rows predate scrape-limit metadata. Do not churn generic X lanes, but do let bookmarks
        # upgrade once into the deliberate-save deep-read budget.
        if not isinstance(limits, dict):
            return self.source_kind != "x_bookmark"
        try:
            prev_articles = int(limits.get("max_articles", 0))
            prev_chars = int(limits.get("article_max_chars", 0))
        except (TypeError, ValueError):
            return False
        return prev_articles >= self.max_articles and prev_chars >= self.article_max_chars

    def _endpoint(self, user_id: str, max_results: int) -> str:
        raise NotImplementedError

    def _effective_max(self) -> int:
        """Clamp this run to the remaining daily budget (guards against API-quota burn)."""
        if self.daily_cap <= 0:
            return self.max_results
        seen = self.store.items_seen_since(self.name, _midnight_utc_iso())
        return max(0, min(self.max_results, self.daily_cap - seen))

    def _extra_params(self) -> str:
        """Per-lane query suffix (e.g. ``&since_id=…``). Default: none."""
        return ""

    def fetch(self) -> Iterable[IntelItem]:
        budget = self._effective_max()
        if budget <= 0:
            logger.info("lane=%s daily cap reached; skipping fetch", self.name)
            return
        # resolve_user_id() itself costs a User read ($0.01) — skip it for lanes keyed on a list id.
        user_id = self._user_id or (resolve_user_id() if self.needs_user else "")
        yield from self._fetch_pages(user_id, budget)

    def _fetch_pages(self, user_id: str, budget: int) -> Iterable[IntelItem]:
        """One page (X caps max_results at 100; one page is plenty for a personal digest).
        Subclasses override for since_id/pagination. Cost: X bills $0.005 per post returned."""
        payload = self._run(self._endpoint(user_id, min(budget, 100)) + self._extra_params())
        yield from self._process(payload)

    def _adaptive_pages(self, user_id: str, budget: int, page: int) -> Iterable[IntelItem]:
        """Walk a reverse-chron feed newest-first in small pages and STOP at the first page that
        overlaps an already-stored item — by then the whole contiguous prefix of new items is
        captured. Costs ~one small page/run when nothing's new (vs re-buying a fixed page every run),
        and never silently drops an item the way a fixed page does when more than ``page`` arrive
        between runs. Works on any feed with ``pagination_token`` (bookmarks + lists — neither has a
        reliable ``since_id``)."""
        page = max(1, page)
        token: Optional[str] = None
        fetched = 0
        while fetched < budget:
            url = self._endpoint(user_id, min(page, budget - fetched))
            if token:
                url += f"&pagination_token={token}"
            payload = self._run(url)
            data = payload.get("data") or []
            if not data:
                break
            overlap = any(
                self.store.get_item(make_item_id(self.name, str(t.get("id")))) is not None
                for t in data
            )
            yield from self._process(payload)
            fetched += len(data)
            token = (payload.get("meta") or {}).get("next_token")
            if overlap or not token:
                break

    def _process(self, payload: dict[str, Any]) -> Iterable[IntelItem]:
        includes = payload.get("includes") or {}
        users = _index(includes.get("users") or [], "id")
        ref_tweets = _index(includes.get("tweets") or [], "id")
        media = _index(includes.get("media") or [], "media_key")

        for tweet in payload.get("data") or []:
            item = map_tweet(
                tweet, users, source=self.name, source_kind=self.source_kind, route=self.route
            )
            if item is None:
                continue
            # skip network re-enrichment for tweets we've already enriched (merge keeps prior
            # state) — but DO re-enrich if a prior pass skipped scraping and now we want it.
            existing = self.store.get_item(make_item_id(self.name, str(tweet["id"])))
            already = existing is not None and existing.status in (
                "enriched", "scored", "routed", "delivered", "actioned", "dismissed"
            )
            already_done = already and (not self.do_scrape or self._scrape_current(existing))
            if self.do_enrich and not already_done:
                try:
                    x_enrich.enrich_item(
                        item, tweet, ref_tweets,
                        media_by_key=media,
                        do_scrape=self.do_scrape,
                        github_token=self.github_token,
                        summarize=self.summarize,
                        max_articles=self.max_articles,
                        article_max_chars=self.article_max_chars,
                    )
                except Exception as exc:  # noqa: BLE001 — never let enrichment drop an item
                    logger.warning("lane=%s enrich failed for %s: %r", self.name, tweet.get("id"), exc)
                if self.fetch_threads:
                    self._attach_thread(item, tweet, existing)
            elif existing is not None:
                # A re-fetched, already-enriched tweet arrives as bare text; keep the stored
                # context block (quote/parent/author thread/articles) instead of dropping it.
                x_enrich.rebuild_context_text(item, existing.enrichment)
            yield item

    def _attach_thread(self, item: IntelItem, tweet: dict[str, Any], existing) -> None:
        """Thread context once per save: carry a stored fetch through re-enrichment, else fetch
        when enabled and the save is in a conversation. A failure is logged; the save stays."""
        if existing is not None and thread_fetched(existing.enrichment):
            prior = existing.enrichment
            x_enrich.apply_thread_context(item, {
                "author_thread": prior["thread"].get("author_thread"),
                "replies": prior.get("replies"),
                "fetched_at": prior["thread"]["context_fetched_at"],
            })
            return
        if not thread_fetch_enabled() or not in_conversation(item.enrichment):
            return
        try:
            context = fetch_save_thread(str(tweet["id"]), author=item.author,
                                        author_id=tweet.get("author_id"),
                                        conversation_id=tweet.get("conversation_id"))
        except Exception as exc:  # noqa: BLE001 — thread context is a bonus, never sinks a save
            logger.warning("lane=%s thread context failed for %s: %r", self.name, tweet.get("id"), exc)
            return
        x_enrich.apply_thread_context(item, context)


class XBookmarksAdapter(_XAdapter):
    """Intentional saves -> #x-bookmarks + unified digest."""

    name = "x-bookmark"
    source_kind = "x_bookmark"
    route = ["x_bookmarks"]
    fetch_threads = True  # a bookmark is a deliberate "analyse this" — pull its thread too
    max_articles_env = "X_BOOKMARK_MAX_ARTICLES"
    article_max_chars_env = "X_BOOKMARK_ARTICLE_MAX_CHARS"
    default_max_articles = 10
    default_article_max_chars = 40000

    def _endpoint(self, user_id: str, max_results: int) -> str:
        return (
            f"/2/users/{user_id}/bookmarks?max_results={max_results}"
            f"&expansions={_EXPANSIONS}&tweet.fields={_TWEET_FIELDS}"
            f"&user.fields={_USER_FIELDS}&media.fields={_MEDIA_FIELDS}"
        )

    def _fetch_pages(self, user_id: str, budget: int) -> Iterable[IntelItem]:
        # bookmarks have no since_id -> adaptive newest-first paging.
        yield from self._adaptive_pages(
            user_id, budget, int(os.environ.get("X_BOOKMARKS_PAGE", "10"))
        )

    def collect(self) -> tuple[int, int]:
        """Store the page, then group every bookmark into its story."""
        counts = super().collect()
        self.store.refresh_bookmark_stories()
        return counts


class XFollowingAdapter(_XAdapter):
    """Home reverse-chronological timeline -> #x-following + unified digest."""

    name = "x-following"
    source_kind = "x_following"
    route = ["x_following"]

    def _endpoint(self, user_id: str, max_results: int) -> str:
        return (
            f"/2/users/{user_id}/timelines/reverse_chronological?max_results={max_results}"
            f"&expansions={_EXPANSIONS}&tweet.fields={_TWEET_FIELDS}"
            f"&user.fields={_USER_FIELDS}&media.fields={_MEDIA_FIELDS}"
        )

    def _extra_params(self) -> str:
        """``since_id`` = newest timeline post we already hold, so X returns only genuinely-new posts
        (not a fixed 50 that re-buys what we've seen). Empty on the first run. Saves most when the
        timeline is quiet; when >max_results new posts land in a window it returns the capped page as
        before."""
        since = self.store.max_native_id(self.name)
        return f"&since_id={since}" if since else ""


class XListAdapter(_XAdapter):
    """A curated X List (yours OR anyone's public list) -> unified digest. ``list_id`` is the number
    in ``x.com/i/lists/<ID>``. Reads any public list; only private lists are owner-only. Its read
    transport is independently selectable; bookmarks and following remain on xurl.

    Per-list ``source`` (``x-list:<id>``) so dedup + adaptive-paging overlap are scoped to each list;
    ``source_kind='x_list'`` aggregates them for one health lane."""

    name = "x-list"  # class-level default (base requires it); refined to x-list:<id> per instance
    source_kind = "x_list"
    route = ["x_list"]
    needs_user = False  # keyed on list_id, not the authed user

    def __init__(self, store: ItemStore, *, list_id: str, label: Optional[str] = None, **kw: Any) -> None:
        super().__init__(store, **kw)
        self.list_id = str(list_id).strip()
        self.name = f"x-list:{self.list_id}"
        self.label = label or self.name
        self.fetched_rows = 0
        self._collecting = False

        configured = (os.environ.get("X_LIST_PROVIDER") or "auto").strip().lower()
        if configured not in {"auto", "twitterapi", "xurl"}:
            raise ValueError("X_LIST_PROVIDER must be one of: auto, twitterapi, xurl")
        if configured == "auto":
            configured = (
                "twitterapi" if (os.environ.get("TWITTERAPI_IO_KEY") or "").strip() else "xurl"
            )
        self.provider = configured
        if self.provider == "twitterapi":
            self._run = self._run_twitterapi

    def collect(self) -> tuple[int, int]:
        """Stream this adapter only: resume its generator AFTER each item upsert commits.

        SourceAdapter.collect materializes fetch() before storing anything; using that consumer
        would let page checkpoints overtake their data. Bare fetch() remains a non-acking preview.
        """
        run_id = self.store.start_run(self.name)
        new = updated = seen = 0
        self.fetched_rows = 0
        self._collecting = True
        stream = iter(self.fetch())
        try:
            for item in stream:
                if self.store.upsert_item(item):
                    new += 1
                else:
                    updated += 1
                seen += 1
            self.fetched_rows = max(self.fetched_rows, seen)
            self.store.finish_run(
                run_id, items_seen=self.fetched_rows, items_new=new, status="ok",
            )
            logger.info("lane=%s collected seen=%d new=%d updated=%d",
                        self.name, self.fetched_rows, new, updated)
            return new, updated
        except Exception as exc:
            self.fetched_rows = max(self.fetched_rows, seen)
            self.store.finish_run(
                run_id, items_seen=self.fetched_rows, items_new=new, status="error", error=repr(exc),
            )
            logger.exception("lane=%s collection failed", self.name)
            raise
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()
            self._collecting = False

    def _process(self, payload: dict[str, Any]) -> Iterable[IntelItem]:
        # Account returned rows, including duplicates/unmappable rows, not only newly stored IDs.
        self.fetched_rows += len(payload.get("data") or [])
        yield from super()._process(payload)

    @property
    def pending_window(self) -> bool:
        checkpoint = self.store.x_list_checkpoint(self.name)
        return checkpoint is not None and checkpoint["completed_until"] != checkpoint["until_time"]

    def _run_twitterapi(self, path: str, *, timeout: int = 60) -> dict[str, Any]:
        """Translate the existing official-v2 list request into one twitterapi.io page read."""
        parsed = urllib.parse.urlsplit(path)
        if parsed.path != f"/2/lists/{self.list_id}/tweets":
            raise RuntimeError(
                f"X list provider=twitterapi cannot translate endpoint {parsed.path!r}"
            )
        cursor: Optional[str] = None
        for parameter in parsed.query.split("&"):
            name, separator, value = parameter.partition("=")
            if name == "pagination_token" and separator:
                # parse_qs treats ``+`` as a space; provider cursors are opaque, so preserve it.
                cursor = urllib.parse.unquote(value)
                break
        from .. import x_gateway

        try:
            return x_gateway.fetch_list_page(self.list_id, cursor=cursor, timeout=timeout)
        except Exception as exc:
            raise RuntimeError(f"X list provider=twitterapi failed: {exc}") from exc

    def _endpoint(self, user_id: str, max_results: int) -> str:  # user_id unused (needs_user=False)
        return (
            f"/2/lists/{self.list_id}/tweets?max_results={max_results}"
            f"&expansions={_EXPANSIONS}&tweet.fields={_TWEET_FIELDS}"
            f"&user.fields={_USER_FIELDS}&media.fields={_MEDIA_FIELDS}"
        )

    #: Overlap the inclusive ``sinceTime`` boundary by this much so a tweet published in the same
    #: second as our watermark cannot fall through the gap. Duplicates are harmless (the store
    #: upsert de-duplicates by id); a missed tweet is not.
    _INCREMENTAL_OVERLAP_SECONDS = 120
    _INCREMENTAL_PAGE_SIZE = 20

    def _incremental_pages(self, budget: int) -> Iterable[IntelItem]:
        """Drain one frozen window; budget/page stops retain its older unseen tail.

        The provider returns up to 20 rows per page. Bound calls by ceil(allowance/20), even
        on sparse pages, and count raw rows rather than unique inserts. Empty pages or a whole
        page strictly before since_time exhaust the window; has_next_page=True alone does not.
        """
        from .. import x_gateway

        if budget <= 0:
            return
        checkpoint = self.store.x_list_checkpoint(self.name)
        if checkpoint is None or checkpoint["completed_until"] == checkpoint["until_time"]:
            watermark = (
                checkpoint["completed_until"] if checkpoint else None
            )
            if watermark is None:
                stamp = _parse_created_at(self.store.max_published_at(self.name))
                if stamp is None:
                    return  # bounded newest-first bootstrap, not historical backfill
                watermark = int(stamp.timestamp())
            now = int(utcnow().timestamp())
            if checkpoint is not None and now <= watermark:
                return  # no newer wall-clock window yet
            checkpoint = {
                "source": self.name,
                "since_time": watermark - self._INCREMENTAL_OVERLAP_SECONDS,
                "until_time": max(watermark, now),
                "cursor": None,
                "completed_until": None if checkpoint is None else watermark,
                "cursor_history": [],
            }
            # Freeze BEFORE the request: even partial first-page persistence must not move since.
            self.store.save_x_list_checkpoint(**checkpoint)

        replies = os.environ.get("X_LIST_INCLUDE_REPLIES")
        include_replies = None if replies is None else replies.strip() == "1"
        fetched = 0
        page_limit = (budget + self._INCREMENTAL_PAGE_SIZE - 1) // self._INCREMENTAL_PAGE_SIZE
        for _page in range(page_limit):
            if fetched >= budget:
                return
            try:
                payload = x_gateway.fetch_list_tweets(
                    self.list_id, since_time=checkpoint["since_time"],
                    until_time=checkpoint["until_time"], include_replies=include_replies,
                    cursor=checkpoint["cursor"],
                )
            except Exception:
                # Expired opaque cursors cannot pin a list forever. Do not retry here; the next
                # collection replays this SAME frozen window from the start, never a newer since.
                if checkpoint["cursor"] is not None:
                    checkpoint["cursor"] = None
                    checkpoint["cursor_history"] = []
                    self.store.save_x_list_checkpoint(**checkpoint)
                raise
            data = payload.get("data")
            if isinstance(data, list):
                # Even a repeated/malformed continuation already incurred this page's row reads.
                self.fetched_rows += len(data)
            meta = payload.get("meta")
            if not isinstance(data, list) or not isinstance(meta, dict):
                raise RuntimeError(f"X list {self.label}: malformed incremental page")
            cursor = meta.get("next_token")
            if cursor is not None and (not isinstance(cursor, str) or not cursor.strip()):
                raise RuntimeError(f"X list {self.label}: malformed continuation cursor")
            stamps = [_parse_created_at(row.get("created_at")) for row in data]
            exhausted = (
                not data or cursor is None
                or all(stamp is not None and int(stamp.timestamp()) < checkpoint["since_time"]
                       for stamp in stamps)
            )
            if not exhausted and cursor in checkpoint["cursor_history"]:
                raise RuntimeError(f"X list {self.label}: repeated continuation cursor; window retained")
            fetched += len(data)
            # WHOLE page; collect persists each yield before allowing this generator to advance.
            yield from super()._process(payload)
            checkpoint["cursor"] = None if exhausted else cursor
            if exhausted:
                checkpoint["completed_until"] = checkpoint["until_time"]
                checkpoint["cursor_history"] = []
            else:
                checkpoint["cursor_history"].append(cursor)
            if self._collecting:
                self.store.save_x_list_checkpoint(**checkpoint)
            if exhausted:
                return

    def _fetch_pages(self, user_id: str, budget: int) -> Iterable[IntelItem]:
        # Incremental time-bounded reads by default on the twitterapi provider; X_LIST_INCREMENTAL=0
        # restores the adaptive newest-first paging that re-buys the top page every run.
        incremental = (
            self.provider == "twitterapi"
            and os.environ.get("X_LIST_INCREMENTAL", "1") == "1"
        )
        produced = 0
        if incremental:
            for item in self._incremental_pages(budget):
                produced += 1
                item.provenance["list_id"] = self.list_id
                item.provenance["list_label"] = self.label
                item.provenance["fetch_method"] = "twitterapi-incremental"
                yield item
            if produced or self.store.max_published_at(self.name):
                return
            # no watermark yet -> fall through and bootstrap this list with a normal page

        for item in self._adaptive_pages(
            user_id, budget, int(os.environ.get("X_LIST_PAGE", "30"))
        ):
            item.provenance["list_id"] = self.list_id
            item.provenance["list_label"] = self.label
            if self.provider == "twitterapi":
                item.provenance["fetch_method"] = "twitterapi"
            yield item
