"""Tests for the personalized scorer (pure prompt-build + response-parse + store pass).

    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel.schema import IntelItem
from intel.store import ItemStore
from intel import llm_backend
from intel import scorer as _scorer
from intel.scorer import (
    build_batch_scoring_prompt,
    build_scoring_prompt,
    calibration_review,
    parse_batch_score_response,
    parse_score_response,
    ProfileScorer,
)

PROFILE = "I care about detection engineering and vulnerability research. Noise: celebrity news."


def _mk(text="", condensed=None):
    it = IntelItem(source="rss", source_kind="rss", native_id="s:1", title="t", url="u", text=text)
    if condensed is not None:
        it.enrichment["condensed"] = condensed
    return it


class ScoreBody(unittest.TestCase):
    def test_prefers_condensed_whole(self):
        it = _mk(text="x" * 9000, condensed="DENSE SUMMARY")
        self.assertEqual(_scorer._score_body(it), "DENSE SUMMARY")

    def test_condensed_capped(self):
        it = _mk(text="x", condensed="d" * 5000)
        self.assertEqual(len(_scorer._score_body(it)), 4000)

    def test_raw_under_threshold_whole(self):
        it = _mk(text="a" * 2000)
        self.assertEqual(_scorer._score_body(it), "a" * 2000)

    def test_raw_over_threshold_truncated(self):
        it = _mk(text="a" * 5000)
        body = _scorer._score_body(it)
        self.assertEqual(body, "a" * 3000 + "…")

    def test_raw_reads_text_first_not_summary(self):
        # text-first (matches condense._body / brief_engine._brief_content). should_condense
        # decides on `text or summary`; the scorer must read the SAME field or it can truncate an
        # item condense left alone. Here text (2000) is under the raw limit so it's read whole; a
        # summary-first read would return the 3000-char-truncated 5000-char summary instead.
        it = IntelItem(source="rss", source_kind="rss", native_id="s:1", title="t", url="u",
                       text="a" * 2000, summary="b" * 5000)
        body = _scorer._score_body(it)
        self.assertEqual(body, "a" * 2000)
        self.assertEqual(len(body), 2000)
        self.assertNotIn("…", body)

    def test_prompt_uses_condensed(self):
        _sys, user = _scorer.build_scoring_prompt("profile", _mk(text="x" * 9000, condensed="DENSE"))
        self.assertIn("DENSE", user)


def item(**kw) -> IntelItem:
    base = dict(source="rss", source_kind="rss", native_id="n1",
                title="VPN appliance exploited in the wild", url="https://x/1")
    base.update(kw)
    return IntelItem(**base)


class PromptTests(unittest.TestCase):
    def test_prompt_includes_profile_and_item(self):
        system, user = build_scoring_prompt(PROFILE, item(tags=["vpn", "exploit"]))
        self.assertIn("detection engineering", user)
        self.assertIn("VPN appliance exploited", user)
        self.assertIn("vpn, exploit", user)
        self.assertIn("relevance_to_me", system)

    def test_topic_vocabulary_is_the_configured_collections_plus_other(self):
        from intel import vocabulary

        slugs = tuple(c["slug"] for c in vocabulary.COLLECTIONS)
        self.assertTrue(slugs)
        self.assertEqual(_scorer.TOPIC_TAG_VOCAB, slugs + ("other",))
        for tag in _scorer.TOPIC_TAG_VOCAB:
            with self.subTest(tag=tag):
                self.assertRegex(tag, r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
                self.assertIn(tag, _scorer.TOPIC_TAG_GUIDANCE)

    def test_body_truncated(self):
        long = "x" * 5000
        _, user = build_scoring_prompt(PROFILE, item(summary=long))
        self.assertLess(len(user), 5000 + len(PROFILE) + 600)
        self.assertIn("…", user)


class ParseTests(unittest.TestCase):
    def test_clean_json(self):
        s, r, tag = parse_score_response(
            '{"relevance_to_me": 9, "reason": "vpn exploit", "topic_tag": "vuln-research"}')
        self.assertEqual(s, 9.0)
        self.assertEqual(r, "vpn exploit")
        self.assertEqual(tag, "vuln-research")

    def test_fenced_json_with_prose(self):
        s, r, tag = parse_score_response('here:\n```json\n{"relevance_to_me": 7.5, "reason": "x"}\n```')
        self.assertEqual(s, 7.5)
        self.assertEqual(tag, "")            # absent topic_tag → ""

    def test_score_key_fallback(self):
        s, _, _ = parse_score_response('{"score": 4}')
        self.assertEqual(s, 4.0)

    def test_clamped(self):
        self.assertEqual(parse_score_response('{"relevance_to_me": 99}')[0], 10.0)
        self.assertEqual(parse_score_response('{"relevance_to_me": -3}')[0], 0.0)

    def test_no_json_raises(self):
        with self.assertRaises(ValueError):
            parse_score_response("sorry, I cannot")

    def test_tag_absent_is_empty(self):
        self.assertEqual(parse_score_response('{"relevance_to_me": 5, "reason": "x"}')[2], "")

    def test_tag_normalized(self):
        # spaces → dashes, lowercased
        self.assertEqual(
            parse_score_response('{"relevance_to_me": 5, "reason": "x", "topic_tag": "Vuln Research"}')[2],
            "vuln-research")
        # underscores and repeat/edge junk collapse to a clean slug
        self.assertEqual(
            parse_score_response('{"relevance_to_me": 5, "reason": "x", "topic_tag": "  Local__AI!! "}')[2],
            "local-ai")

    def test_malformed_tag_never_raises_but_keeps_score(self):
        # unusable tag → "", the valid score still returns (score is the contract, tag is best-effort)
        s, _r, tag = parse_score_response('{"relevance_to_me": 6, "reason": "x", "topic_tag": "!!!"}')
        self.assertEqual(s, 6.0)
        self.assertEqual(tag, "")
        # non-string tag is tolerated too
        self.assertEqual(
            parse_score_response('{"relevance_to_me": 6, "reason": "x", "topic_tag": 123}')[2], "")

    def test_batch_fenced_json_with_surrounding_prose(self):
        parsed = parse_batch_score_response(
            'results follow:\n```json\n[{"item": 1, "relevance_to_me": 7, '
            '"reason": "x", "topic_tag": "Local AI"}]\n```\ndone',
            1,
        )
        self.assertEqual(parsed, {1: (7.0, "x", "local-ai")})

    def test_batch_invalid_or_out_of_range_entries_are_omitted(self):
        parsed = parse_batch_score_response(
            '[{"item": 1, "relevance_to_me": 11, "reason": "bad"}, '
            '{"item": 2, "relevance_to_me": 6, "reason": "ok"}, '
            '{"item": 4, "relevance_to_me": 5, "reason": "wrong index"}]',
            3,
        )
        self.assertEqual(parsed, {2: (6.0, "ok", "")})


class FakeClient:
    def __init__(self, response: str):
        self.response = response
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return self.response

class RecordingClient:
    """Deterministic fake client that records exact prompts and returns queued responses."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    @property
    def calls(self):
        return len(self.prompts)

    def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class PerItemClient:
    """Fake client that raises for items whose prompt contains ``fail_marker``, else returns ``response``.

    The marker rides in the item title, which build_scoring_prompt injects into the user prompt — lets a
    single run mix successes and a targeted failure (for the incremental-persistence test)."""

    def __init__(self, response: str, fail_marker: str):
        self.response = response
        self.fail_marker = fail_marker
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if self.fail_marker in user:
            raise RuntimeError("boom")
        return self.response


class ScorerTests(unittest.TestCase):
    def test_score_into_writes_fields(self):
        sc = ProfileScorer(
            FakeClient('{"relevance_to_me": 8, "reason": "on-topic", "topic_tag": "vuln-research"}'),
            PROFILE)
        it = item()
        score, reason, tag = sc.score_into(it)
        self.assertEqual(score, 8.0)
        self.assertEqual(tag, "vuln-research")
        self.assertEqual(it.scores["relevance_to_me"], 8.0)
        self.assertEqual(it.provenance["relevance_reason"], "on-topic")
        self.assertEqual(it.provenance["topic_tag"], "vuln-research")   # authoritative facet tag
        self.assertIn("vuln-research", it.tags)                          # also mirrored into tags[]
        self.assertEqual(it.status, "scored")

    def test_truncated_single_reply_retries_once_without_reasoning(self):
        class RunawayClient:
            def __init__(self, second):
                self.calls, self.second = [], second

            def complete(self, system, user, *, reasoning=None):
                self.calls.append(reasoning)
                if len(self.calls) == 1 or self.second is None:
                    raise _scorer.ProviderTruncationError("reply truncated at the token ceiling")
                return self.second

        client = RunawayClient('{"relevance_to_me": 7, "reason": "ok"}')
        self.assertEqual(ProfileScorer(client, PROFILE).score(item())[0], 7.0)
        self.assertEqual(client.calls, [None, False])
        still = RunawayClient(None)
        with self.assertRaises(_scorer.ProviderTruncationError):
            ProfileScorer(still, PROFILE).score(item())
        self.assertEqual(still.calls, [None, False])

    def test_tag_appended_when_new(self):
        sc = ProfileScorer(
            FakeClient('{"relevance_to_me": 7, "reason": "x", "topic_tag": "vuln-research"}'), PROFILE)
        it = item(tags=["exploit"])
        sc.score_into(it)
        self.assertEqual(it.tags, ["exploit", "vuln-research"])          # existing kept + new appended

    def test_tag_dedup_case_insensitive_against_existing(self):
        # The source already tagged it "Vuln-Research"; the scorer's "vuln-research" must not duplicate it
        sc = ProfileScorer(
            FakeClient('{"relevance_to_me": 7, "reason": "x", "topic_tag": "vuln-research"}'), PROFILE)
        it = item(tags=["Vuln-Research", "exploit"])
        sc.score_into(it)
        self.assertEqual(it.tags, ["Vuln-Research", "exploit"])         # unchanged (no dup, none dropped)
        self.assertEqual(it.provenance["topic_tag"], "vuln-research")   # provenance still records the slug

    def test_no_tag_leaves_tags_and_provenance_untouched(self):
        sc = ProfileScorer(FakeClient('{"relevance_to_me": 5, "reason": "x"}'), PROFILE)
        it = item(tags=["vpn"])
        sc.score_into(it)
        self.assertEqual(it.tags, ["vpn"])
        self.assertNotIn("topic_tag", it.provenance)

    def test_malformed_tag_still_scores_without_writing_tag(self):
        sc = ProfileScorer(
            FakeClient('{"relevance_to_me": 6, "reason": "x", "topic_tag": "!!!"}'), PROFILE)
        it = item(tags=["vpn"])
        score, _reason, tag = sc.score_into(it)
        self.assertEqual(score, 6.0)
        self.assertEqual(tag, "")
        self.assertEqual(it.tags, ["vpn"])
        self.assertNotIn("topic_tag", it.provenance)

    def test_score_store_skips_already_scored_and_persists(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_item(item(native_id="a"))
        already = item(native_id="b")
        already.scores["relevance_to_me"] = 5.0
        store.upsert_item(already)

        client = FakeClient('{"relevance_to_me": 6, "reason": "ok"}')
        n = ProfileScorer(client, PROFILE).score_store(store)
        self.assertEqual(n, 1)            # only the unscored one
        self.assertEqual(client.calls, 1)
        got = store.get_item(item(native_id="a").id)
        self.assertEqual(got.scores["relevance_to_me"], 6.0)

    def test_bad_response_skipped_not_fatal(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_item(item(native_id="a"))
        n = ProfileScorer(FakeClient("garbage"), PROFILE).score_store(store)
        self.assertEqual(n, 0)            # skipped, no crash

    def test_provider_error_captured_for_alert(self):
        from intel.scorer import ProviderError

        class TerminalClient:
            def __init__(self):
                self.calls = 0

            def complete(self, system, user):
                self.calls += 1
                raise ProviderError("out of credits", status=402, terminal=True)

        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        for i in range(4):
            store.upsert_item(item(native_id=f"n{i}"))
        client = TerminalClient()
        sc = ProfileScorer(client, PROFILE)
        with mock.patch.dict(os.environ, {"SCORER_BATCH_SIZE": "8"}):
            n = sc.score_store(store, concurrency=1)
        self.assertEqual(n, 0)                       # nothing scored
        self.assertEqual(sc.last_attempted, 4)
        self.assertEqual(sc.last_failures, 4)
        self.assertEqual(client.calls, 1)             # one failed chunk, four failed items
        self.assertIsNotNone(sc.last_provider_error)
        self.assertTrue(sc.last_provider_error.terminal)

    def test_run_stats_reset_between_runs(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_item(item(native_id="a"))
        sc = ProfileScorer(FakeClient('{"relevance_to_me": 5, "reason": "ok"}'), PROFILE)
        sc.score_store(store, concurrency=1)         # scores 'a' cleanly
        self.assertEqual(sc.last_failures, 0)
        self.assertIsNone(sc.last_provider_error)

    def _run_partial_failure(self, concurrency: int) -> None:
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        good = item(native_id="good", title="good item")
        bad = item(native_id="bad", title="BOOM item")   # BOOM marker → client raises for this one
        store.upsert_item(good)
        store.upsert_item(bad)
        client = PerItemClient('{"relevance_to_me": 7, "reason": "ok", "topic_tag": "ai-tooling"}', "BOOM")
        sc = ProfileScorer(client, PROFILE)
        with mock.patch.dict(os.environ, {"SCORER_BATCH_SIZE": "1"}):
            n = sc.score_store(store, concurrency=concurrency)
        self.assertEqual(n, 1)                          # only the good item scored
        self.assertEqual(sc.last_failures, 1)
        # the good item was upserted the moment its score landed — a kill after this keeps that progress
        self.assertIn("relevance_to_me", store.get_item(good.id).scores)
        self.assertEqual(store.get_item(good.id).provenance.get("topic_tag"), "ai-tooling")
        self.assertNotIn("relevance_to_me", store.get_item(bad.id).scores)  # failure never persisted

    def test_incremental_persist_on_partial_failure_concurrent(self):
        self._run_partial_failure(concurrency=4)

    def test_incremental_persist_on_partial_failure_sequential(self):
        self._run_partial_failure(concurrency=1)

    def test_concurrency_resolves_from_env(self):
        import concurrent.futures as cf
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        for i in range(3):
            store.upsert_item(item(native_id=f"n{i}", title=f"t{i}"))
        captured: dict[str, int] = {}
        real = cf.ThreadPoolExecutor

        def spy(max_workers=None, **kw):
            captured["max_workers"] = max_workers
            return real(max_workers=max_workers, **kw)

        sc = ProfileScorer(FakeClient('{"relevance_to_me": 5, "reason": "x"}'), PROFILE)
        with mock.patch.object(cf, "ThreadPoolExecutor", spy), \
                mock.patch.dict(
                    os.environ, {"SCORER_CONCURRENCY": "7", "SCORER_BATCH_SIZE": "1"}
                ):
            sc.score_store(store)                        # concurrency=None → resolve from env
        self.assertEqual(captured["max_workers"], 7)

    def test_concurrency_defaults_to_4_without_env(self):
        import concurrent.futures as cf
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        for i in range(3):
            store.upsert_item(item(native_id=f"n{i}", title=f"t{i}"))
        captured: dict[str, int] = {}
        real = cf.ThreadPoolExecutor

        def spy(max_workers=None, **kw):
            captured["max_workers"] = max_workers
            return real(max_workers=max_workers, **kw)

        env = {k: v for k, v in os.environ.items() if k != "SCORER_CONCURRENCY"}
        env["SCORER_BATCH_SIZE"] = "1"
        sc = ProfileScorer(FakeClient('{"relevance_to_me": 5, "reason": "x"}'), PROFILE)
        with mock.patch.object(cf, "ThreadPoolExecutor", spy), \
                mock.patch.dict(os.environ, env, clear=True):
            sc.score_store(store)
        self.assertEqual(captured["max_workers"], 4)

    def test_concurrency_applies_to_batch_chunks(self):
        import concurrent.futures as cf
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        for i in range(4):
            store.upsert_item(item(native_id=f"batch-{i}", title=f"batch title {i}"))
        captured = {}
        real = cf.ThreadPoolExecutor

        def spy(max_workers=None, **kw):
            captured["max_workers"] = max_workers
            return real(max_workers=max_workers, **kw)

        response = json.dumps([
            {"item": 1, "relevance_to_me": 5, "reason": "first", "topic_tag": "ai-tooling"},
            {"item": 2, "relevance_to_me": 6, "reason": "second", "topic_tag": "local-ai"},
        ])
        client = FakeClient(response)
        with mock.patch.object(cf, "ThreadPoolExecutor", spy), \
                mock.patch.dict(os.environ, {"SCORER_BATCH_SIZE": "2"}):
            n = ProfileScorer(client, PROFILE).score_store(store, concurrency=3)
        self.assertEqual(n, 4)
        self.assertEqual(client.calls, 2)
        self.assertEqual(captured["max_workers"], 3)


class BatchScoringTests(unittest.TestCase):
    def _store_with_items(self, count=3):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        for index in range(1, count + 1):
            store.upsert_item(item(
                native_id=f"batch-{index}",
                title=f"batch title {index}",
                author=f"author {index}",
                text=f"body {index}",
                tags=[f"tag-{index}"],
                scores={"relevance": float(index)},
            ))
        return store

    def test_batch_prompt_contains_profile_once_and_every_item(self):
        items = [
            item(
                native_id=f"prompt-{index}",
                title=f"unique title {index}",
                author=f"unique author {index}",
                text=f"unique body {index}",
                tags=[f"unique-tag-{index}"],
                scores={"relevance": float(index)},
            )
            for index in range(1, 4)
        ]
        preferences = "Avoid repeated launch chatter."
        system, user = build_batch_scoring_prompt(PROFILE, items, preferences)

        self.assertEqual(user.count(PROFILE), 1)
        self.assertEqual(user.count(preferences), 1)
        for index in range(1, 4):
            self.assertIn(f"ITEM {index}:", user)
            self.assertIn(f"title: unique title {index}", user)
            self.assertIn(f"author: unique author {index}", user)
            self.assertIn(f"baseline_score: {float(index)}", user)
            self.assertIn(f"tags: unique-tag-{index}", user)
            self.assertIn(f"body: unique body {index}", user)
        self.assertIn(_scorer.TOPIC_TAG_GUIDANCE, system)

    def test_well_formed_batch_scores_every_item_in_one_call(self):
        store = self._store_with_items()
        pending = store.list_items(limit=10)
        response = json.dumps([
            {
                "item": index,
                "relevance_to_me": index + 4,
                "reason": f"reason {item_.native_id}",
                "topic_tag": "ai-tooling",
            }
            for index, item_ in enumerate(pending, 1)
        ])
        client = RecordingClient(response)

        with mock.patch.dict(os.environ, {"SCORER_BATCH_SIZE": "8"}):
            n = ProfileScorer(client, PROFILE).score_store(store, concurrency=1)

        self.assertEqual(n, 3)
        self.assertEqual(client.calls, 1)
        for index, pending_item in enumerate(pending, 1):
            scored = store.get_item(pending_item.id)
            self.assertEqual(scored.scores["relevance_to_me"], float(index + 4))
            self.assertEqual(scored.provenance["relevance_reason"], f"reason {pending_item.native_id}")
            self.assertEqual(scored.provenance["topic_tag"], "ai-tooling")

    def test_missing_batch_entry_falls_back_for_only_that_item(self):
        store = self._store_with_items()
        pending = store.list_items(limit=10)
        batch_response = json.dumps([
            {"item": 1, "relevance_to_me": 4, "reason": "batch one", "topic_tag": "other"},
            {"item": 3, "relevance_to_me": 6, "reason": "batch three", "topic_tag": "biotech"},
        ])
        fallback_response = json.dumps({
            "relevance_to_me": 9,
            "reason": "single fallback",
            "topic_tag": "vuln-research",
        })
        client = RecordingClient(batch_response, fallback_response)

        with mock.patch.dict(os.environ, {"SCORER_BATCH_SIZE": "8"}):
            n = ProfileScorer(client, PROFILE).score_store(store, concurrency=1)

        self.assertEqual(n, 3)
        self.assertEqual(client.calls, 2)
        self.assertEqual(
            client.prompts[1],
            build_scoring_prompt(PROFILE, pending[1]),
        )
        self.assertEqual(store.get_item(pending[0].id).scores["relevance_to_me"], 4.0)
        self.assertEqual(store.get_item(pending[1].id).scores["relevance_to_me"], 9.0)
        self.assertEqual(store.get_item(pending[2].id).scores["relevance_to_me"], 6.0)

    def test_batch_size_one_uses_exact_single_item_prompts(self):
        store = self._store_with_items(count=2)
        pending = store.list_items(limit=10)
        response = '{"relevance_to_me": 5, "reason": "single", "topic_tag": "other"}'
        client = RecordingClient(response, response)
        expected_prompts = [build_scoring_prompt(PROFILE, item_) for item_ in pending]

        with mock.patch.dict(os.environ, {"SCORER_BATCH_SIZE": "1"}):
            n = ProfileScorer(client, PROFILE).score_store(store, concurrency=1)

        self.assertEqual(n, 2)
        self.assertEqual(client.prompts, expected_prompts)

    def test_mislabelled_session_rows_cannot_reach_scorer(self):
        store = self._store_with_items(count=1)
        blocked = (
            item(source="sessions", source_kind="rss", native_id="masked-source", text="PRIVATE A"),
            item(source="rss", source_kind="claude-code", native_id="masked-kind", text="PRIVATE B"),
        )
        for row in blocked:
            store.upsert_item(row)
        column_only = item(native_id="masked-column", text="PRIVATE C")
        store.upsert_item(column_only)
        store._conn.execute("UPDATE items SET source = ? WHERE id = ?", ("sessions", column_only.id))
        response = '{"relevance_to_me": 5, "reason": "allowed", "topic_tag": "other"}'
        client = RecordingClient(response)
        scorer = ProfileScorer(client, PROFILE)
        with mock.patch.dict(os.environ, {"SCORER_BATCH_SIZE": "8"}):
            self.assertEqual(scorer.score_store(store, concurrency=1), 1)
        self.assertEqual(scorer.last_attempted, 1)
        for row in blocked:
            with self.subTest(source=row.source, source_kind=row.source_kind):
                self.assertNotIn("relevance_to_me", store.get_item(row.id).scores)
                with self.assertRaisesRegex(ValueError, "not eligible for model input"):
                    scorer.score(row)
                with self.assertRaisesRegex(ValueError, "not eligible for model input"):
                    scorer._score_chunk([item(), row])
        self.assertEqual(client.calls, 1)
        self.assertNotIn("PRIVATE", client.prompts[0][1])


class PreferencesTests(unittest.TestCase):
    def test_prompt_injects_preferences_when_present(self):
        _, user = build_scoring_prompt(PROFILE, item(), "Declined celebrity news because it's noise.")
        self.assertIn("LEARNED PREFERENCES", user)
        self.assertIn("Declined celebrity news", user)

    def test_prompt_omits_preferences_when_empty(self):
        _, user = build_scoring_prompt(PROFILE, item(), "")
        self.assertNotIn("LEARNED PREFERENCES", user)

    def test_from_path_loads_preferences_beside_profile(self):
        d = Path(tempfile.mkdtemp())
        (d / "profile.md").write_text(PROFILE, encoding="utf-8")
        (d / "preferences-learned.md").write_text("Declined X because Y.", encoding="utf-8")
        sc = ProfileScorer.from_path(FakeClient("{}"), d / "profile.md")
        self.assertIn("Declined X because Y.", sc.preferences_text)

    def test_from_path_no_preferences_file_is_fine(self):
        d = Path(tempfile.mkdtemp())
        (d / "profile.md").write_text(PROFILE, encoding="utf-8")
        sc = ProfileScorer.from_path(FakeClient("{}"), d / "profile.md")
        self.assertEqual(sc.preferences_text, "")


def _fake_call(out, ok=True):
    calls = []

    def _call(prompt, **kwargs):
        calls.append(prompt)
        return (True, out, "") if ok else (False, "", "model unavailable")
    _call.calls = calls
    return _call


class CalibrationReviewTests(unittest.TestCase):
    def test_default_seam_is_the_calibration_purpose_backend(self):
        import inspect
        from intel import llm_backend
        default = inspect.signature(calibration_review).parameters["call"].default
        self.assertIs(default.func, llm_backend.complete)
        self.assertEqual(default.keywords, {"purpose": "calibration_review"})

    def test_calibration_review_summarizes(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        it = item(native_id="a")
        it.scores["relevance_to_me"] = 9.0
        it.provenance["relevance_reason"] = "looks aligned"
        store.upsert_item(it)
        call = _fake_call("Item a looks over-scored.")
        out = calibration_review(store, sample=5, call=call)
        self.assertIn("over-scored", out)
        self.assertIn("looks aligned", call.calls[0])
        failed = calibration_review(store, sample=5, call=_fake_call("", ok=False))
        self.assertIn("calibration review failed: model unavailable", failed)

    def test_calibration_review_empty_store(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        self.assertEqual(calibration_review(store, call=_fake_call("x")), "")


class BackendClientTests(unittest.TestCase):
    def test_complete_is_one_scoring_role_generate_call(self):
        with mock.patch("intel.llm_backend.generate", return_value="reply") as generate:
            out = _scorer.BackendClient().complete("sys", "user", reasoning=False)
        self.assertEqual(out, "reply")
        generate.assert_called_once_with("sys", "user", purpose="scorer", reasoning=False)
        self.assertEqual(llm_backend.role_for(_scorer.BackendClient().purpose), "scoring")

    def test_truncated_batch_falls_back_to_per_item_scoring(self):
        # A truncated BATCH reply costs only the items that cannot fit, never the whole chunk.
        class TruncatingClient:
            def complete(self, system, user, **kwargs):
                if "CONTENT ITEMS:" in user:  # the multi-item batch prompt
                    raise _scorer.ProviderTruncationError("batch reply truncated")
                if "BADITEM" in user:  # this one item truncates even alone
                    raise _scorer.ProviderTruncationError("item reply truncated")
                return json.dumps({"relevance_to_me": 5, "reason": "ok"})

        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        for i in range(10):
            title = "BADITEM" if i == 0 else f"fine {i}"
            store.upsert_item(IntelItem(source="feed", source_kind="rss", native_id=f"n:{i}",
                                        title=title, url=f"http://e/{i}", text=title))
        scorer = ProfileScorer(client=TruncatingClient(), profile_text="p")
        with mock.patch.dict("os.environ", {"SCORER_BATCH_SIZE": "8"}), \
             mock.patch("intel.scorer.logger"):
            scored = scorer.score_store(store, concurrency=1)
        self.assertEqual(scored, 9)
        self.assertEqual(scorer.last_failures, 1)
        self.assertIsInstance(scorer.last_provider_error, _scorer.ProviderTruncationError)

if __name__ == "__main__":
    unittest.main()
