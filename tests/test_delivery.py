"""Tests for the personalized digest builder (pure; no network).

    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import io
import unittest
import urllib.error
from email.message import Message
from unittest import mock

from intel import delivery
from intel.schema import IntelItem
from intel.delivery import build_digest, select_for_digest, _rel_any


def item(rel=None, *, nid, title="T", **kw) -> IntelItem:
    it = IntelItem(source="rss", source_kind="rss", native_id=nid,
                   title=title, url=f"https://x/{nid}", **kw)
    if rel is not None:
        it.scores["relevance_to_me"] = rel
    return it


class BuildDigestTests(unittest.TestCase):
    def test_ranks_desc_and_filters_threshold(self):
        items = [item(3, nid="a"), item(9, nid="b"), item(7, nid="c")]
        chunks = build_digest(items, title="t", threshold=6.0)
        body = "\n".join(chunks)
        self.assertIn("https://x/b", body)
        self.assertIn("https://x/c", body)
        self.assertNotIn("https://x/a", body)        # below threshold
        # b (9) appears before c (7)
        self.assertLess(body.index("https://x/b"), body.index("https://x/c"))

    def test_empty_when_nothing_qualifies(self):
        self.assertEqual(build_digest([item(2, nid="a")], title="t", threshold=6.0), [])

    def test_header_and_count(self):
        chunks = build_digest([item(8, nid="a")], title="2026-06-17")
        self.assertIn("Daily Digest — 2026-06-17", chunks[0])
        self.assertIn("1 items", chunks[0])

    def test_reason_used_when_present(self):
        it = item(8, nid="a")
        it.provenance["relevance_reason"] = "active exploitation"
        chunks = build_digest([it], title="t")
        self.assertIn("active exploitation", chunks[0])

    def test_chunks_stay_under_discord_limit(self):
        # many long items force multiple messages
        items = [item(7 + (i % 3) * 0.1, nid=str(i), title="Headline " * 20,
                      summary="reason " * 40) for i in range(40)]
        chunks = build_digest(items, title="t", threshold=6.0, max_items=40)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 2000)

    def test_max_items_cap(self):
        items = [item(8, nid=str(i)) for i in range(50)]
        chunks = build_digest(items, title="t", max_items=10)
        body = "\n".join(chunks)
        self.assertEqual(body.count("**8.0**"), 10)

    def test_unscored_item_reads_zero(self):
        it = IntelItem(source="rss", source_kind="rss", native_id="z",
                       title="T", url="https://x/z")
        it.scores["relevance"] = 7.0  # not a personalized score
        self.assertEqual(_rel_any(it), 0.0)


class RawFeedTests(unittest.TestCase):
    def _unscored(self, nid):
        # a plain feed kind (NOT an always-show save), so "excludes unscored" tests the gate
        return IntelItem(source="rss", source_kind="rss", native_id=nid,
                         title="T", url=f"https://x/{nid}")

    def test_personalized_excludes_unscored(self):
        # curated digest must ignore items lacking a personalized score
        items = [item(8, nid="a"), self._unscored("b")]
        chosen = select_for_digest(items, threshold=6.0, max_items=10, personalized=True)
        self.assertEqual([i.native_id for i in chosen], ["a"])

    def test_raw_no_filter_includes_everything(self):
        # threshold<0 (per-lane raw) keeps even unscored items
        items = [item(1, nid="a"), self._unscored("b")]
        chosen = select_for_digest(items, threshold=-1.0, max_items=10, personalized=False)
        self.assertEqual(len(chosen), 2)

    def test_raw_floor_drops_noise(self):
        items = [item(5, nid="hi"), item(1, nid="lo")]
        chosen = select_for_digest(items, threshold=2.0, max_items=10, personalized=False)
        self.assertEqual([i.native_id for i in chosen], ["hi"])  # 1.0 dropped

    def test_deliberate_saves_bypass_threshold(self):
        # x_bookmark + youtube_save are always shown (even below threshold / unscored);
        # x_following subscriptions are still score-gated.
        bm = item(1, nid="bm"); bm.source_kind = "x_bookmark"
        yt = self._unscored("yt"); yt.source_kind = "youtube_save"
        fol = item(1, nid="fol"); fol.source_kind = "x_following"
        chosen = select_for_digest([bm, yt, fol], threshold=6.0, max_items=10, personalized=True)
        self.assertEqual({i.native_id for i in chosen}, {"bm", "yt"})

    def test_saves_bypass_raw_floor(self):
        bm = item(1, nid="bm"); bm.source_kind = "x_bookmark"
        rss = item(1, nid="rss")
        chosen = select_for_digest([bm, rss], threshold=2.0, max_items=10, personalized=False)
        ids = {i.native_id for i in chosen}
        self.assertIn("bm", ids)        # save survives the floor
        self.assertNotIn("rss", ids)    # ordinary 1.0 item dropped

    def test_compact_omits_reason(self):
        it = item(8, nid="a")
        it.provenance["relevance_reason"] = "should not appear in compact"
        compact = build_digest([it], title="t", threshold=-1.0, compact=True, personalized=False)
        self.assertNotIn("should not appear", "\n".join(compact))
        rich = build_digest([it], title="t")
        self.assertIn("should not appear", "\n".join(rich))


class EmbedTests(unittest.TestCase):
    def test_build_embed_has_content_link_score(self):
        it = item(7.2, nid="a", title="Runtime take", text="The new runtime is not doing well, here's why")
        it.author = "@example_author"
        e = delivery._build_embed(it, personalized=False)
        self.assertEqual(e["url"], "https://x/a")
        self.assertIn("Runtime take", e["title"])
        self.assertIn("The new runtime is not doing well", e["description"])  # the actual content shows
        self.assertIn("7.2", e["footer"]["text"])
        self.assertIn("rss", e["footer"]["text"])
        self.assertEqual(e["author"]["name"], "@example_author")

    def test_build_embed_truncates_long_body(self):
        e = delivery._build_embed(item(5, nid="b", text="x" * 1000), personalized=False)
        self.assertLessEqual(len(e["description"]), 520)            # well under Discord's 4096
        self.assertTrue(e["description"].endswith("…"))

    def test_personalized_adds_why_raw_omits_it(self):
        it = item(8, nid="c", text="body text here")
        it.provenance["relevance_reason"] = "active exploitation in the wild"
        self.assertIn("active exploitation", delivery._build_embed(it, personalized=True)["description"])
        self.assertNotIn("active exploitation",
                         delivery._build_embed(it, personalized=False).get("description", ""))

    def test_embed_messages_chunk_within_discord_limits(self):
        items = [item(7, nid=str(i), title=f"T{i}", text="word " * 60) for i in range(25)]
        msgs = delivery.build_embed_messages(items, title="t", threshold=-1.0, max_items=25,
                                             personalized=False)
        self.assertGreater(len(msgs), 1)                           # 25 items -> multiple messages
        for m in msgs:
            self.assertLessEqual(len(m["embeds"]), 10)             # <=10 embeds/message
            self.assertLessEqual(sum(delivery._embed_chars(e) for e in m["embeds"]), 5800)
        self.assertIn("25 items", msgs[0]["content"])              # header on first message only
        self.assertEqual(msgs[1]["content"], "")

    def test_embed_messages_empty_when_nothing_qualifies(self):
        self.assertEqual(
            delivery.build_embed_messages([item(1, nid="a")], title="t", threshold=6.0,
                                          personalized=True), [])

    def test_deliver_digest_rich_posts_embeds(self):
        posted = []
        with mock.patch.object(
            delivery, "post_to_discord",
            lambda url, content="", *, embeds=None: posted.append((content, embeds)) or 204,
        ):
            n = delivery.deliver_digest([item(8, nid="a", title="Title", text="the actual tweet text")],
                                        "https://hook", title="t", threshold=-1.0,
                                        compact=False, personalized=False)
        self.assertEqual(n, 1)
        _content, embeds = posted[0]
        self.assertEqual(embeds[0]["url"], "https://x/a")
        self.assertIn("the actual tweet text", embeds[0]["description"])


class DigestDocumentTests(unittest.TestCase):
    def test_one_document_lists_all_items_with_brief(self):
        a = item(8, nid="a", title="GLM-5.2")
        a.provenance["relevance_reason"] = "New SOTA open model. Matters for your local-agent setup."
        b = item(7, nid="b", title="Weekly reports")
        b.provenance["relevance_reason"] = "Automate weekly reports with Claude Code."
        msgs = delivery.build_digest_document([a, b], title="t", threshold=6.0)
        self.assertEqual(len(msgs), 1)                          # ONE message, not a card per item
        embeds = msgs[0]["embeds"]
        self.assertEqual(len(embeds), 1)                        # both items in ONE embed-document
        desc = embeds[0]["description"]
        self.assertIn("GLM-5.2", desc)
        self.assertIn("Weekly reports", desc)
        self.assertIn("local-agent setup", desc)               # the scoring model's brief is each line's body
        self.assertLess(desc.index("GLM-5.2"), desc.index("Weekly reports"))  # ranked desc (8 before 7)
        self.assertIn("2 items", embeds[0]["title"])

    def test_empty_when_nothing_qualifies(self):
        self.assertEqual(delivery.build_digest_document([item(2, nid="a")], title="t", threshold=6.0), [])

    def test_long_digest_splits_under_discord_caps(self):
        items = [item(7, nid=str(i), title=f"Headline {i} " * 5) for i in range(60)]
        for it in items:
            it.provenance["relevance_reason"] = "brief " * 40
        msgs = delivery.build_digest_document(items, title="t", threshold=6.0, max_items=60)
        for m in msgs:
            self.assertLessEqual(len(m["embeds"]), 10)
            self.assertLessEqual(sum(len(e.get("title", "")) + len(e["description"]) for e in m["embeds"]), 5800)
            for e in m["embeds"]:
                self.assertLessEqual(len(e["description"]), 4096)

    def test_deliver_digest_document_path(self):
        posted = []
        a = item(8, nid="a", title="X"); a.provenance["relevance_reason"] = "why it matters"
        with mock.patch.object(delivery, "post_to_discord",
                               lambda url, content="", *, embeds=None: posted.append(embeds) or 204):
            n = delivery.deliver_digest([a], "https://hook", title="t", threshold=6.0, document=True)
        self.assertEqual(n, 1)
        self.assertIn("why it matters", posted[0][0]["description"])   # document builder was used


class _Resp:
    status = 204
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _http_429():
    hdrs = Message()
    hdrs["Retry-After"] = "0"
    return urllib.error.HTTPError("https://x", 429, "Too Many Requests", hdrs, io.BytesIO(b"{}"))


class PostToDiscordTests(unittest.TestCase):
    def test_retries_on_429_then_succeeds(self):
        calls = []
        def fake_urlopen(req, timeout=20):
            calls.append(1)
            if len(calls) == 1:
                raise _http_429()
            return _Resp()
        with mock.patch.object(delivery.urllib.request, "urlopen", fake_urlopen), \
             mock.patch.object(delivery.time, "sleep") as slept:
            status = delivery.post_to_discord("https://x", "hi")
        self.assertEqual(status, 204)
        self.assertEqual(len(calls), 2)      # retried once after the 429
        slept.assert_called_once()           # honored Retry-After

    def test_embeds_included_and_empty_content_omitted(self):
        captured = {}
        def fake_urlopen(req, timeout=20):
            captured["body"] = req.data
            return _Resp()
        with mock.patch.object(delivery.urllib.request, "urlopen", fake_urlopen):
            delivery.post_to_discord("https://x", "", embeds=[{"title": "hi"}])
        import json as _json
        payload = _json.loads(captured["body"])
        self.assertEqual(payload["embeds"][0]["title"], "hi")
        self.assertNotIn("content", payload)   # empty content key omitted

    def test_rejects_empty_payload_without_sending(self):
        with mock.patch.object(delivery.urllib.request, "urlopen") as urlopen:
            for kwargs in ({}, {"embeds": []}, {"content": " \n\t", "embeds": []}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    delivery.post_to_discord("https://example.invalid/webhook", **kwargs)
        urlopen.assert_not_called()

    def test_raises_after_exhausting_retries(self):
        def always_429(req, timeout=20):
            raise _http_429()
        with mock.patch.object(delivery.urllib.request, "urlopen", always_429), \
             mock.patch.object(delivery.time, "sleep"):
            with self.assertRaises(urllib.error.HTTPError):
                delivery.post_to_discord("https://x", "hi", max_retries=2)


if __name__ == "__main__":
    unittest.main()
