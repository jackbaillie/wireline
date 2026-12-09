"""Enrichment for X (Twitter) items.

Adds expanded links, linked-article text, GitHub repository metadata, and quote, reply, and
thread context from X API-shaped data. URL entities supply ``expanded_url`` and
``unwound_url`` when available, so this module never resolves t.co short links directly.

What gets scraped: only the **external articles a tweet links to** — never x.com/twitter.com.

Split into pure functions (parse the API payload; fully unit-tested offline) and best-effort
network helpers (GitHub metadata, article fetch) that the orchestrator ``enrich_item`` wires up.
Network deps are lazy/stdlib so the core package stays import-clean and tests run without a network.
"""

from __future__ import annotations

import html
import logging
import re
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Any, Callable, Optional

from .. import public_fetch

logger = logging.getLogger(__name__)

_STATUS_RE = re.compile(r"https?://(?:www\.)?(?:x|twitter)\.com/[^/]+/status/(\d+)", re.I)
_GITHUB_RE = re.compile(r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", re.I)
_TCO_RE = re.compile(r"https?://t\.co/\w+", re.I)
# x.com / twitter.com / t.co are X-internal — never scraped as "external articles".
_X_HOST_RE = re.compile(r"https?://(?:www\.)?(?:x\.com|twitter\.com|t\.co)\b", re.I)


#: Wall-clock cap on one article fetch, redirects included.
ARTICLE_DEADLINE_SECONDS = 20.0


# --- pure payload parsing ----------------------------------------------------

def tweet_text(tweet: dict[str, Any]) -> str:
    """Full display text: note_tweet (long tweets) wins over the truncated ``text``;
    an attached X article's title is appended for context."""
    note = (tweet.get("note_tweet") or {}).get("text")
    body = note or tweet.get("text") or ""
    article = (tweet.get("article") or {}).get("title")
    if article and article not in body:
        body = f"{body}\n\n[Article] {article}".strip()
    return body.strip()


def article_body(tweet: dict[str, Any]) -> str:
    """Full body of a native X Article: ``article.plain_text`` (present for ~7/8 Articles, up to
    ~20k chars), falling back to ``preview_text``. Empty string when the tweet isn't an Article.
    The body is NOT in a separate read endpoint — it rides on the tweet's ``article`` field, so we
    just have to stop discarding it."""
    art = tweet.get("article") or {}
    if not art:
        return ""
    return (art.get("plain_text") or "").strip() or (art.get("preview_text") or "").strip()


def is_status_url(url: str) -> bool:
    """True for an x.com/twitter.com /status/ link (a quoted/linked tweet, not an article)."""
    return bool(_STATUS_RE.match(url or ""))


def extract_expanded_urls(tweet: dict[str, Any]) -> list[str]:
    """Real outbound URLs from ``entities.urls`` (unwound > expanded), minus self/quote links.

    t.co shorteners and links back to tweets are dropped — the latter are handled as thread
    context. Order-preserving and de-duplicated.
    """
    out: list[str] = []
    seen: set[str] = set()
    url_sources = list((tweet.get("entities") or {}).get("urls") or [])
    # a native Article with no inline body (empty plain_text) usually links to the real source
    # (e.g. a Substack) — fold its own outbound links in so that source gets scraped.
    art = tweet.get("article") or {}
    if art and not (art.get("plain_text") or "").strip():
        url_sources += list((art.get("entities") or {}).get("urls") or [])
    for u in url_sources:
        url = u.get("unwound_url") or u.get("expanded_url") or u.get("url") or ""
        # drop X-internal links (t.co, status, articles, profiles); keep only external URLs
        if not url or _X_HOST_RE.match(url):
            continue
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def quoted_status_urls(tweet: dict[str, Any]) -> list[str]:
    """Quoted/linked tweet URLs found in the entities (used to enrich thread context)."""
    out = []
    for u in (tweet.get("entities") or {}).get("urls") or []:
        url = u.get("expanded_url") or u.get("unwound_url") or ""
        if is_status_url(url):
            out.append(url)
    return out


def build_thread(tweet: dict[str, Any], tweets_by_id: dict[str, dict]) -> dict[str, Any]:
    """Reconstruct conversation context from ``referenced_tweets`` + the ``includes.tweets`` map.

    Returns root/parent/quoted/retweeted ids and short text snippets of referenced tweets so the
    scorer sees what a reply/quote is actually about.
    """
    thread: dict[str, Any] = {
        "root_id": tweet.get("conversation_id"),
        "parent_id": None,
        "quoted_id": None,
        "retweeted_id": None,
        "referenced": [],
    }
    for ref in tweet.get("referenced_tweets") or []:
        rid, rtype = ref.get("id"), ref.get("type")
        if rtype == "replied_to":
            thread["parent_id"] = rid
        elif rtype == "quoted":
            thread["quoted_id"] = rid
        elif rtype == "retweeted":
            thread["retweeted_id"] = rid
        ref_tweet = tweets_by_id.get(rid)
        if ref_tweet:
            snippet = (tweet_text(ref_tweet) or "")[:280]
            thread["referenced"].append({"id": rid, "type": rtype, "text": snippet})
    return thread


# Thread-context posts and replies are stored at the same cap the old reply fetch used.
THREAD_TEXT_MAX_CHARS = 400
_CONTEXT_SEPARATOR = "\n\n--- context ---\n"


def _parent_id(tweet: dict[str, Any]) -> Optional[str]:
    for ref in tweet.get("referenced_tweets") or []:
        if ref.get("type") == "replied_to" and ref.get("id"):
            return str(ref["id"])
    return None


def _likes(tweet: dict[str, Any]) -> int:
    return int((tweet.get("public_metrics") or {}).get("like_count") or 0)


def author_thread(tweets: list[dict[str, Any]], *, saved_id: str, author_id: str,
                  max_chars: int = THREAD_TEXT_MAX_CHARS) -> list[dict[str, Any]]:
    """The saved post author's OWN thread around the save, chronological, save excluded.

    Kept: the author's self-reply chain above the save (ancestors while the parent is theirs) and
    every author post that replies, transitively, to a kept post. The author's replies to other
    people's comments are not the thread and are dropped."""
    by_id = {str(t["id"]): t for t in tweets if t.get("id")}
    own = {tid for tid, t in by_id.items() if str(t.get("author_id") or "") == str(author_id)}
    saved_id = str(saved_id)
    kept = {saved_id}
    current = by_id.get(saved_id)
    while current is not None:
        parent = _parent_id(current)
        if parent is None or parent not in own or parent in kept:
            break
        kept.add(parent)
        current = by_id[parent]
    grew = True
    while grew:
        grew = False
        for tid in own - kept:
            if _parent_id(by_id[tid]) in kept:
                kept.add(tid)
                grew = True
    posts = []
    for tid in sorted(kept - {saved_id}, key=int):
        text = (tweet_text(by_id[tid]) or "")[:max_chars]
        if text:
            posts.append({"id": tid, "text": text, "created_at": by_id[tid].get("created_at"),
                          "position": "before" if int(tid) < int(saved_id) else "after"})
    return posts


def top_replies(tweets: list[dict[str, Any]], *, saved_id: str, author_id: str,
                limit: int = 5, max_chars: int = THREAD_TEXT_MAX_CHARS) -> list[dict[str, Any]]:
    """Up to ``limit`` other-author replies by likes; the save's ancestors are never replies."""
    by_id = {str(t["id"]): t for t in tweets if t.get("id")}
    ancestors, current = set(), by_id.get(str(saved_id))
    while current is not None and (parent := _parent_id(current)) and parent not in ancestors:
        ancestors.add(parent)
        current = by_id.get(parent)
    others = [t for tid, t in by_id.items()
              if tid != str(saved_id) and tid not in ancestors and _parent_id(t)
              and str(t.get("author_id") or "") != str(author_id) and tweet_text(t)]
    top = sorted(others, key=_likes, reverse=True)[:limit]
    return [{"id": str(t["id"]), "text": tweet_text(t)[:max_chars], "likes": _likes(t)} for t in top]


def rebuild_context_text(item, enrichment: dict[str, Any]) -> None:
    """Re-derive ``item.text``'s appended ``--- context ---`` block from stored enrichment, keeping
    the saved text before the separator. Same block ``enrich_item`` appends."""
    saved = (item.text or "").partition(_CONTEXT_SEPARATOR)[0]
    ctx = context_block(enrichment.get("thread") or {}, enrichment.get("linked_articles") or [])
    item.text = f"{saved}{_CONTEXT_SEPARATOR}{ctx}".strip() if ctx else saved


def apply_thread_context(item, context: dict[str, Any]) -> None:
    """Store fetched thread context (``author_thread``, ``replies``, ``fetched_at``) on the item
    and refresh its appended context text. Used on first ingest and on re-enrichment (carrying
    the stored context)."""
    thread = dict(item.enrichment.get("thread") or {})
    thread["author_thread"] = list(context.get("author_thread") or [])
    thread["context_fetched_at"] = context["fetched_at"]
    item.enrichment["thread"] = thread
    item.enrichment["replies"] = list(context.get("replies") or [])
    rebuild_context_text(item, item.enrichment)


def detect_github_repos(urls: list[str]) -> list[tuple[str, str]]:
    """Extract (owner, repo) pairs from GitHub URLs, de-duplicated, repo suffix cleaned."""
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for url in urls:
        m = _GITHUB_RE.match(url)
        if not m:
            continue
        owner, repo = m.group(1), m.group(2)
        if repo.endswith(".git"):
            repo = repo[:-4]
        if owner.lower() in {"orgs", "sponsors", "marketplace", "features"}:
            continue
        key = (owner, repo)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def context_block(thread: dict[str, Any], articles: list[dict[str, Any]]) -> str:
    """Compact text appended to a tweet's body so the scorer sees quote/thread/article context.
    The author's own thread posts (``thread["author_thread"]``) follow the referenced snippets;
    one already shown as a referenced snippet (the replied-to parent) is not repeated."""
    parts: list[str] = []
    shown = set()
    for ref in thread.get("referenced") or []:
        if ref.get("text"):
            parts.append(f"[{ref.get('type', 'ref')}] {ref['text']}")
            shown.add(str(ref.get("id")))
    for post in thread.get("author_thread") or []:
        if post.get("text") and str(post.get("id")) not in shown:
            parts.append(f"[author thread, {post.get('position') or 'after'} save] {post['text']}")
    for art in articles:
        title = art.get("title") or art.get("url")
        summary = art.get("summary") or (art.get("text") or "")[:280]
        if title:
            parts.append(f"[link] {title}: {summary}".strip())
    return "\n".join(parts)


# --- best-effort network helpers (lazy/stdlib; short timeouts) ---------------

_UA = "wireline-x/0.1 (+https://github.com)"


def fetch_github_meta(
    owner: str, repo: str, *, token: Optional[str] = None, timeout: int = 10
) -> Optional[dict[str, Any]]:
    """GET api.github.com/repos/{owner}/{repo} -> compact metadata. None on any failure."""
    import json

    headers = {"User-Agent": _UA, "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"https://api.github.com/repos/{owner}/{repo}", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            d = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        logger.info("github meta failed for %s/%s: %r", owner, repo, exc)
        return None
    return {
        "full_name": d.get("full_name"),
        "description": d.get("description"),
        "stars": d.get("stargazers_count"),
        "language": d.get("language"),
        "topics": d.get("topics") or [],
        "url": d.get("html_url"),
    }


class _TextExtractor(HTMLParser):
    """Minimal readability: collect visible text + <title>, skip script/style."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._in_title = False
        self.title = ""
        self.chunks: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg") and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._skip:
            return
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title += text
        else:
            self.chunks.append(text)


def _extract_html(raw: str) -> tuple[str, str]:
    """Return (title, text) from HTML with the stdlib parser; ("", "") if it cannot parse."""
    parser = _TextExtractor()
    try:
        parser.feed(raw)
    except Exception:  # noqa: BLE001
        return "", ""
    return html.unescape(parser.title).strip(), " ".join(" ".join(parser.chunks).split())


def _truncation_marker(omitted: int, max_chars: int) -> str:
    marker = f"\n\n[truncated: omitted {omitted} chars]"
    if len(marker) <= max_chars:
        return marker
    compact = f"\n[+{omitted} chars]"
    if len(compact) <= max_chars:
        return compact
    tiny = f"[+{omitted}]"
    return tiny if len(tiny) <= max_chars else ""


def _truncate_text(text: str, max_chars: int) -> str:
    """Bound text to ``max_chars`` and mark omitted content when truncating when possible."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    while True:
        marker = _truncation_marker(omitted, max_chars)
        if not marker:
            return text[:max_chars]
        keep = max_chars - len(marker)
        new_omitted = len(text) - keep
        if new_omitted == omitted:
            return text[:keep] + marker
        omitted = new_omitted


def fetch_article(url: str, *, timeout: int = 8, max_chars: int = 4000) -> Optional[dict[str, Any]]:
    """Fetch + extract an external article's title/text. None on failure or non-HTML.

    ``url`` comes from content, so it goes through ``public_fetch``: public hosts only, every
    redirect re-checked, at most ``ARTICLE_DEADLINE_SECONDS`` of wall-clock time.
    """
    try:
        resp = public_fetch.fetch(url, headers={"User-Agent": _UA}, timeout=timeout,
                                  max_bytes=2_000_000, deadline=ARTICLE_DEADLINE_SECONDS,
                                  truncate=True)
    except (OSError, ValueError) as exc:
        logger.info("article fetch failed for %s: %r", url, exc)
        return None
    if not 200 <= resp.status < 300:
        logger.info("article fetch failed for %s: HTTP %s", url, resp.status)
        return None
    ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if ctype and not ctype.startswith(("text/html", "application/xhtml")):
        return None
    raw = resp.body.decode("utf-8", errors="replace")
    title, text = _extract_html(raw)
    if not text:
        return None
    return {"url": url, "title": title, "text": _truncate_text(text, max_chars)}


# --- orchestration -----------------------------------------------------------

def enrich_item(
    item,  # IntelItem (avoid import cycle in type hint)
    tweet: dict[str, Any],
    tweets_by_id: dict[str, dict],
    *,
    media_by_key: Optional[dict[str, dict]] = None,
    do_github: bool = True,
    do_scrape: bool = True,
    github_token: Optional[str] = None,
    summarize: Optional[Callable[[str, str], str]] = None,
    max_articles: int = 2,
    article_max_chars: int = 4000,
) -> None:
    """Populate ``item.enrichment`` (+ canonical_url, richer text) from a tweet.

    Every network step is best-effort; failures are logged and skipped so one bad link can't
    drop the item. Sets ``item.status = 'enriched'``.
    """
    expanded = extract_expanded_urls(tweet)
    thread = build_thread(tweet, tweets_by_id)

    item.enrichment["expanded_urls"] = expanded
    item.enrichment["thread"] = thread
    if tweet.get("public_metrics"):
        item.enrichment["metrics"] = tweet["public_metrics"]
    mbk = media_by_key or {}

    def media_of(source: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {"type": (mbk.get(k) or {}).get("type"), "url": (mbk.get(k) or {}).get("url"), "key": k}
            for k in (source.get("attachments") or {}).get("media_keys") or []
        ]

    if media := media_of(tweet):
        item.enrichment["media"] = media
    # Quoted posts' media arrive via the referenced_tweets.id.attachments.media_keys expansion.
    quoted = tweets_by_id.get(thread["quoted_id"]) if thread["quoted_id"] else None
    if quoted and (quoted_media := media_of(quoted)):
        item.enrichment["quoted_media"] = quoted_media

    # canonical_url: first real outbound link, else keep the tweet permalink
    non_gh = [u for u in expanded if not _GITHUB_RE.match(u)]
    if expanded:
        item.canonical_url = expanded[0]

    # GitHub repo metadata
    if do_github:
        repos = detect_github_repos(expanded)
        gh: list[dict[str, Any]] = []
        for owner, repo in repos:
            meta = fetch_github_meta(owner, repo, token=github_token)
            if meta:
                gh.append(meta)
                if meta.get("language"):
                    item.tags.append(meta["language"].lower())
        if gh:
            item.enrichment["github"] = gh

    # linked articles: scrape, optionally summarize
    articles: list[dict[str, Any]] = []
    if do_scrape:
        for url in non_gh[:max_articles]:
            try:
                art = fetch_article(url, max_chars=article_max_chars)
            except Exception as exc:  # noqa: BLE001 — one bad link never aborts the item
                logger.info("article fetch raised for %s: %r", url, exc)
                continue
            if not art:
                continue
            if summarize and art.get("text"):
                try:
                    art["summary"] = summarize(art.get("title") or url, art["text"])
                except Exception as exc:  # noqa: BLE001
                    logger.info("article summarize failed for %s: %r", url, exc)
            articles.append(art)
    if articles:
        item.enrichment["linked_articles"] = articles

    # fold quote/article context into text so the scorer sees it
    ctx = context_block(thread, articles)
    if ctx:
        item.text = f"{item.text or ''}{_CONTEXT_SEPARATOR}{ctx}".strip()

    # record whether external scraping ran, so a later full pass isn't skipped as "done"
    item.enrichment["scraped"] = bool(do_scrape)
    if do_scrape:
        item.enrichment["scrape_limits"] = {
            "max_articles": max_articles,
            "article_max_chars": article_max_chars,
        }
    item.status = "enriched"
    item.tags = sorted(set(item.tags))
