"""Tests for Smaug-style X enrichment (pure parsing + orchestration, no real network).

    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import unittest
from unittest import mock

from intel import public_fetch
from intel.enrich import x_enrich
from intel.schema import IntelItem


def _item(text="hello"):
    return IntelItem(source="x-bookmark", source_kind="x_bookmark", native_id="1", title="t",
                     url="https://x.com/u/status/1", text=text)


class PureParsingTests(unittest.TestCase):
    def test_tweet_text_prefers_note_tweet(self):
        t = {"text": "short", "note_tweet": {"text": "the full long version"}}
        self.assertEqual(x_enrich.tweet_text(t), "the full long version")

    def test_tweet_text_appends_article_title(self):
        t = {"text": "look", "article": {"title": "Big News"}}
        self.assertIn("[Article] Big News", x_enrich.tweet_text(t))

    def test_article_body_uses_plain_text(self):
        t = {"article": {"title": "T", "plain_text": "the full article body", "preview_text": "prev"}}
        self.assertEqual(x_enrich.article_body(t), "the full article body")

    def test_article_body_falls_back_to_preview_when_plain_empty(self):
        t = {"article": {"title": "T", "plain_text": "", "preview_text": "just the preview"}}
        self.assertEqual(x_enrich.article_body(t), "just the preview")

    def test_article_body_empty_without_article(self):
        self.assertEqual(x_enrich.article_body({"text": "hi"}), "")

    def test_article_urls_included_in_expanded_when_body_empty(self):
        # a native Article whose body lives on a Substack: its own outbound link must be scrapeable
        t = {"article": {"plain_text": "", "entities": {"urls": [
            {"expanded_url": "https://example.substack.com/p/x"}]}}}
        self.assertIn("https://example.substack.com/p/x", x_enrich.extract_expanded_urls(t))

    def test_is_status_url(self):
        self.assertTrue(x_enrich.is_status_url("https://x.com/foo/status/123"))
        self.assertTrue(x_enrich.is_status_url("https://twitter.com/foo/status/123"))
        self.assertFalse(x_enrich.is_status_url("https://example.com/post"))

    def test_extract_expanded_urls_drops_x_internal(self):
        t = {"entities": {"urls": [
            {"url": "https://t.co/a", "expanded_url": "https://example.com/article", "unwound_url": "https://example.com/article"},
            {"url": "https://t.co/b", "expanded_url": "https://x.com/i/article/999"},      # X article
            {"url": "https://t.co/c", "expanded_url": "https://twitter.com/u/status/5"},   # quote
            {"url": "https://t.co/d"},                                                     # bare t.co
        ]}}
        self.assertEqual(x_enrich.extract_expanded_urls(t), ["https://example.com/article"])

    def test_build_thread_quote_and_reply(self):
        t = {
            "conversation_id": "100",
            "referenced_tweets": [{"type": "quoted", "id": "50"}, {"type": "replied_to", "id": "40"}],
        }
        by_id = {"50": {"text": "the quoted tweet"}, "40": {"text": "the parent tweet"}}
        thread = x_enrich.build_thread(t, by_id)
        self.assertEqual(thread["root_id"], "100")
        self.assertEqual(thread["quoted_id"], "50")
        self.assertEqual(thread["parent_id"], "40")
        types = {r["type"]: r["text"] for r in thread["referenced"]}
        self.assertEqual(types["quoted"], "the quoted tweet")

    def test_detect_github_repos(self):
        urls = ["https://github.com/openai/codex", "https://github.com/openai/codex",
                "https://github.com/torvalds/linux.git", "https://example.com"]
        self.assertEqual(x_enrich.detect_github_repos(urls),
                         [("openai", "codex"), ("torvalds", "linux")])


class EnrichItemTests(unittest.TestCase):
    def test_orchestration_offline(self):
        tweet = {
            "id": "1", "text": "see https://t.co/x and https://t.co/g",
            "conversation_id": "1",
            "public_metrics": {"like_count": 9},
            "entities": {"urls": [
                {"url": "https://t.co/x", "unwound_url": "https://example.com/post"},
                {"url": "https://t.co/g", "unwound_url": "https://github.com/openai/codex"},
            ]},
        }
        item = _item(text="see stuff")
        with mock.patch.object(x_enrich, "fetch_article", return_value={"url": "https://example.com/post", "title": "A Post", "text": "body" * 50}), \
             mock.patch.object(x_enrich, "fetch_github_meta", return_value={"full_name": "openai/codex", "stars": 5, "language": "Rust", "topics": [], "description": "d", "url": "u"}):
            x_enrich.enrich_item(item, tweet, {},
                                 summarize=lambda title, body: "SUMMARY")
        self.assertEqual(item.status, "enriched")
        self.assertEqual(item.enrichment["expanded_urls"],
                         ["https://example.com/post", "https://github.com/openai/codex"])
        self.assertEqual(item.enrichment["github"][0]["full_name"], "openai/codex")
        self.assertIn("rust", item.tags)
        self.assertEqual(item.enrichment["linked_articles"][0]["summary"], "SUMMARY")
        self.assertEqual(item.enrichment["metrics"], {"like_count": 9})
        self.assertIn("--- context ---", item.text)

    def test_enrich_never_raises_on_bad_link(self):
        tweet = {"id": "1", "entities": {"urls": [{"url": "https://t.co/x", "unwound_url": "https://example.com/x"}]}}
        item = _item()
        # a scraper that blows up must not abort enrichment of the whole item
        with mock.patch.object(x_enrich, "fetch_article", side_effect=RuntimeError("boom")), \
             mock.patch.object(x_enrich, "fetch_github_meta", return_value=None):
            x_enrich.enrich_item(item, tweet, {}, do_scrape=True)
        self.assertEqual(item.status, "enriched")
        self.assertEqual(item.enrichment.get("linked_articles", []), [])

    def test_article_max_chars_passed_to_fetch_article(self):
        tweet = {
            "id": "1",
            "entities": {"urls": [
                {"url": "https://t.co/a", "expanded_url": "https://example.com/a"},
                {"url": "https://t.co/b", "expanded_url": "https://example.com/b"},
            ]},
        }
        item = _item()
        with mock.patch.object(x_enrich, "fetch_article", return_value={"url": "u", "title": "T", "text": "body"}) as fetch, \
             mock.patch.object(x_enrich, "fetch_github_meta", return_value=None):
            x_enrich.enrich_item(
                item,
                tweet,
                {},
                do_scrape=True,
                do_github=False,
                max_articles=2,
                article_max_chars=12345,
            )
        self.assertEqual(fetch.call_count, 2)
        self.assertTrue(all(c.kwargs["max_chars"] == 12345 for c in fetch.call_args_list))
        self.assertEqual(item.enrichment["scrape_limits"], {
            "max_articles": 2,
            "article_max_chars": 12345,
        })


def _post(tid, author, parent=None, likes=0, text=None):
    tweet = {"id": tid, "author_id": author, "text": text or f"post {tid}",
             "public_metrics": {"like_count": likes}}
    if parent:
        tweet["referenced_tweets"] = [{"type": "replied_to", "id": parent}]
    return tweet


class ThreadContextTests(unittest.TestCase):
    # 100 (A, root) <- 101 (A, saved) <- 102 (A) <- 105 (A); 103 (B) replies to 101 and gets a
    # reply 104 from A; 99 is A's unrelated post; 106 (C) replies to 102.
    TWEETS = [_post("105", "A", "102"), _post("100", "A"), _post("101", "A", "100"),
              _post("102", "A", "101"), _post("103", "B", "101", likes=9),
              _post("104", "A", "103"), _post("99", "A"), _post("106", "C", "102", likes=2)]

    def test_author_thread_keeps_own_chain_both_directions_without_save(self):
        posts = x_enrich.author_thread(self.TWEETS, saved_id="101", author_id="A")
        self.assertEqual([(p["id"], p["position"]) for p in posts],
                         [("100", "before"), ("102", "after"), ("105", "after")])

    def test_author_thread_caps_text(self):
        tweets = [_post("1", "A"), _post("2", "A", "1", text="x" * 1000)]
        post, = x_enrich.author_thread(tweets, saved_id="1", author_id="A")
        self.assertEqual(len(post["text"]), x_enrich.THREAD_TEXT_MAX_CHARS)

    def test_top_replies_are_other_authors_by_likes_never_ancestors(self):
        tweets = [_post("50", "Z", likes=999), *[dict(t) for t in self.TWEETS]]
        tweets[2]["referenced_tweets"] = [{"type": "replied_to", "id": "50"}]  # root replies to Z
        replies = x_enrich.top_replies(tweets, saved_id="101", author_id="A", limit=5)
        self.assertEqual([r["id"] for r in replies], ["103", "106"])
        self.assertEqual(replies[0], {"id": "103", "text": "post 103", "likes": 9})

    def test_apply_thread_context_rebuilds_context_block(self):
        item = IntelItem(source="x-bookmark", source_kind="x_bookmark", native_id="101", title="t",
                         url="https://x.com/a/status/101",
                         text="Here are the steps\n\n--- context ---\n[replied_to] post 100",
                         enrichment={"thread": {"referenced": [
                             {"id": "100", "type": "replied_to", "text": "post 100"}]},
                             "linked_articles": [{"title": "Guide", "summary": "short"}]})
        x_enrich.apply_thread_context(item, {
            "author_thread": x_enrich.author_thread(self.TWEETS, saved_id="101", author_id="A"),
            "replies": [], "fetched_at": "2026-11-19T00:00:00+00:00"})
        self.assertEqual(item.text, "Here are the steps\n\n--- context ---\n[replied_to] post 100\n"
                                    "[author thread, after save] post 102\n"
                                    "[author thread, after save] post 105\n[link] Guide: short")
        self.assertEqual(item.enrichment["thread"]["context_fetched_at"], "2026-11-19T00:00:00+00:00")


class FetchArticleTests(unittest.TestCase):
    def test_private_and_non_http_links_are_never_fetched(self):
        for url in ("http://127.0.0.1:8300/config", "http://169.254.169.254/latest/meta-data/",
                    "http://[::1]/", "file:///etc/passwd"):
            with self.subTest(url=url), \
                 mock.patch("socket.create_connection", side_effect=AssertionError("connected")):
                self.assertIsNone(x_enrich.fetch_article(url))

    def test_html_article_is_extracted_through_the_guarded_fetch(self):
        page = public_fetch.Fetched(200, b"<html><title>T</title><body><p>" + b"word " * 80
                                    + b"</p></body></html>", {"content-type": "text/html; charset=utf-8"})
        with mock.patch.object(public_fetch, "fetch", return_value=page) as fetch:
            art = x_enrich.fetch_article("https://example.com/a")
        self.assertEqual(art["title"], "T")
        self.assertEqual(fetch.call_args.kwargs["deadline"], x_enrich.ARTICLE_DEADLINE_SECONDS)

    def test_error_status_and_non_html_are_dropped(self):
        for page in (public_fetch.Fetched(404, b"<p>gone</p>", {"content-type": "text/html"}),
                     public_fetch.Fetched(200, b"%PDF", {"content-type": "application/pdf"})):
            with self.subTest(status=page.status), mock.patch.object(public_fetch, "fetch", return_value=page):
                self.assertIsNone(x_enrich.fetch_article("https://example.com/a"))


if __name__ == "__main__":
    unittest.main()
