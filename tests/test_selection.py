"""Tests for the deep-read selector: the single budgeted pass and the chunked queue judgement."""

import inspect
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel import llm_backend
from intel.schema import IntelItem
from intel.selection import (
    SELECTION_PROMPT_MAX_BYTES,
    _JUDGEMENT_PROFILE_MAX_BYTES,
    _full_profile,
    build_selection_prompt,
    parse_selection_output,
    run_selection,
    run_queue_judgement,
)


def _item(index: int) -> IntelItem:
    item = IntelItem(
        source="rss",
        source_kind="rss",
        native_id=str(index),
        title=f"Candidate {index}",
        url=f"https://example/{index}",
        author=f"Author {index}",
        text=f"Body for candidate {index}",
    )
    item.scores = {"relevance_to_me": float(index + 3)}
    return item

def _large_items(count: int, *, text_chars: int = 300) -> list[IntelItem]:
    items = []
    for index in range(count):
        item = _item(index)
        item.title = (f"Candidate {index} " + "title " * 14).strip()
        item.text = (f"Body for candidate {index} " + "excerpt " * text_chars)[:text_chars]
        item.scores = {"relevance_to_me": float(index)}
        items.append(item)
    return items


def _fake_oneshot_reply(reply: str = "", *, ok: bool = True, error: str = ""):
    calls = []

    def oneshot(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return ok, reply, error

    oneshot.calls = calls
    return oneshot


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.items = [_item(i) for i in range(4)]

    def test_mislabelled_items_are_not_prompted(self):
        private_source = _item(10)
        private_source.source = "sessions"
        private_kind = _item(11)
        private_kind.source_kind = "miner"
        for select, kwargs in ((run_selection, {"ceiling": 1}), (run_queue_judgement, {})):
            with self.subTest(select=select.__name__):
                oneshot = _fake_oneshot_reply('{"picks": [{"i": 0, "tags": [], "why": "relevant"}]}')
                excluded = [private_source, private_kind]
                self.assertTrue(select(excluded, oneshot=oneshot, **kwargs).ok)
                self.assertEqual(oneshot.calls, [])
                result = select([*excluded, self.items[0]], oneshot=oneshot, **kwargs)
                self.assertEqual(len(oneshot.calls), 1)
                self.assertEqual([pick[0] for pick in result.picks], [self.items[0]])
                prompt = oneshot.calls[0][0]
                self.assertIn(self.items[0].title, prompt)
                for private in excluded:
                    self.assertNotIn(private.title, prompt)
                    self.assertNotIn(private.text, prompt)

    def test_prompt_contains_every_candidate_and_ceiling(self):
        prompt = build_selection_prompt(
            self.items, ceiling=3, profile="operator profile", projects=["wireline", "postcard"],
        )
        self.assertIn("NEVER more than 3", prompt)
        self.assertIn("operator profile", prompt)
        self.assertIn("wireline, postcard", prompt)
        for index, item in enumerate(self.items):
            self.assertIn(f"[{index}]", prompt)
            self.assertIn(item.title, prompt)
            self.assertIn(item.author, prompt)
            self.assertIn(item.text, prompt)

    def test_400_candidate_prompt_fits_budget(self):
        items = _large_items(400)
        prompt = build_selection_prompt(items, ceiling=80, profile="operator profile")
        prompt_bytes = len(prompt.encode("utf-8"))

        self.assertLessEqual(prompt_bytes, SELECTION_PROMPT_MAX_BYTES)
        self.assertEqual(len(re.findall(r"^\[\d+\]", prompt, re.MULTILINE)), 400)

    def test_1000_candidate_prompt_drops_lowest_scores_until_it_fits(self):
        items = _large_items(1000)
        with self.assertLogs("intel.selection", level="INFO") as captured:
            prompt = build_selection_prompt(items, ceiling=80)

        offered = [
            int(match) for match in re.findall(r"^\[(\d+)\]", prompt, re.MULTILINE)
        ]
        dropped = len(items) - len(offered)
        self.assertGreater(dropped, 0)
        self.assertEqual(
            captured.output,
            [f"INFO:intel.selection:[selection] prompt budget: "
             f"dropped {dropped} lowest-scored of 1000"],
        )
        self.assertEqual(offered, list(range(dropped, 1000)))
        self.assertLessEqual(len(prompt.encode("utf-8")), SELECTION_PROMPT_MAX_BYTES)

    def test_small_pool_keeps_full_excerpt(self):
        items = _large_items(3)
        prompt = build_selection_prompt(items, ceiling=3)

        for item in items:
            self.assertIn(item.title, prompt)
            self.assertIn(item.text, prompt)

    def test_profile_and_projects_are_bounded(self):
        prompt = build_selection_prompt(
            self.items,
            ceiling=3,
            profile="profile " * 20_000,
            projects=["project-" + ("x" * 100)] * 1_000,
        )

        self.assertLessEqual(len(prompt.encode("utf-8")), SELECTION_PROMPT_MAX_BYTES)
        self.assertNotIn("profile " * 2_000, prompt)

    def test_default_seams_are_the_selection_purpose_backend(self):
        for function in (run_selection, run_queue_judgement):
            with self.subTest(function=function.__name__):
                default = inspect.signature(function).parameters["oneshot"].default
                self.assertIs(default.func, llm_backend.complete)
                self.assertEqual(default.keywords, {"purpose": "selection"})

    def test_run_selection_parses_strict_json_and_calls_once(self):
        reply = json.dumps({"picks": [
            {"i": 2, "tags": ["actionable", "keep-worthy"], "why": "Best fit"},
            {"i": 0, "tags": ["time-sensitive"], "why": "Read today"},
        ]})
        fake = _fake_oneshot_reply(reply)
        result = run_selection(self.items, ceiling=3, oneshot=fake, timeout=17)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0][1], {"timeout": 17})
        self.assertIn("Candidate 2", fake.calls[0][0])
        self.assertEqual(
            [(pick[0].id, pick[1], pick[2], pick[3]) for pick in result.picks],
            [
                (self.items[2].id, 1, ["actionable", "keep-worthy"], "Best fit"),
                (self.items[0].id, 2, ["time-sensitive"], "Read today"),
            ],
        )

    def test_fenced_json_is_tolerated(self):
        raw = 'analysis\n```json\n{"picks":[{"i":1,"tags":["actionable"],"why":"why"}]}\n```'
        picks = parse_selection_output(raw, candidates=self.items, ceiling=4)
        assert picks is not None
        self.assertEqual([(p[0].id, p[1]) for p in picks], [(self.items[1].id, 1)])

    def test_out_of_range_and_duplicate_indices_are_dropped(self):
        raw = json.dumps({"picks": [
            {"i": 9, "tags": [], "why": "outside"},
            {"i": 1, "tags": [], "why": "first"},
            {"i": 1, "tags": ["actionable"], "why": "duplicate"},
            {"i": -1, "tags": [], "why": "outside"},
            {"i": 2, "tags": [], "why": "second"},
        ]})
        picks = parse_selection_output(raw, candidates=self.items, ceiling=4)
        assert picks is not None
        self.assertEqual([(p[0].id, p[3]) for p in picks], [
            (self.items[1].id, "first"), (self.items[2].id, "second"),
        ])

    def test_unknown_tags_are_dropped(self):
        raw = json.dumps({"picks": [{
            "i": 0,
            "tags": ["actionable", "interesting", "TIME-SENSITIVE", "actionable"],
            "why": "why",
        }]})
        picks = parse_selection_output(raw, candidates=self.items, ceiling=4)
        assert picks is not None
        self.assertEqual(picks[0][2], ["actionable", "time-sensitive"])

    def test_over_ceiling_is_truncated_and_ranks_are_one_based(self):
        raw = json.dumps({"picks": [
            {"i": i, "tags": [], "why": str(i)} for i in range(4)
        ]})
        picks = parse_selection_output(raw, candidates=self.items, ceiling=2)
        assert picks is not None
        self.assertEqual([(p[0].id, p[1]) for p in picks], [
            (self.items[0].id, 1), (self.items[1].id, 2),
        ])

    def test_run_failure_returns_not_ok(self):
        fake = _fake_oneshot_reply(ok=False, error="claude -p exit 1: rate limited")
        result = run_selection(self.items, ceiling=3, oneshot=fake)
        self.assertFalse(result.ok)
        self.assertEqual(result.picks, [])
        self.assertIn("rate limited", result.error)

    def test_unparseable_success_returns_not_ok(self):
        result = run_selection(self.items, ceiling=3, oneshot=_fake_oneshot_reply("not JSON"))
        self.assertFalse(result.ok)
        self.assertIn("no parseable picks JSON", result.error)


_HEADER_RE = re.compile(r"^\[(\d+)\] source_kind=\S+ \| author=.*? \| title=(.*)$", re.MULTILINE)


def _queue_items(count: int, *, body_chars: int = 400) -> list[IntelItem]:
    """Distinctly titled items whose bodies carry a per-item needle."""
    items = []
    for index in range(count):
        item = _item(index)
        item.title = f"Candidate {index} of {count}"
        item.text = f"NEEDLE-{index} " + ("prose " * body_chars)
        item.scores = {"relevance_to_me": float(index)}
        items.append(item)
    return items


def _reply(indices) -> str:
    return json.dumps({"picks": [
        {"i": index, "tags": ["actionable"], "why": f"pick {index}"} for index in indices
    ]})


def _rendered(payload: str) -> list[str]:
    return [title for _index, title in _HEADER_RE.findall(payload)]


def _picks_first(count: int):
    """Handler that picks the first ``count`` blocks of whatever payload it is given."""
    def handler(payload: str) -> tuple[bool, str, str]:
        return True, _reply(range(min(count, len(_rendered(payload))))), ""
    return handler


def _fails(message: str):
    def handler(_payload: str) -> tuple[bool, str, str]:
        return False, "", message
    return handler


def _fake_oneshot(handlers):
    """Stand in for the ``oneshot`` seam; the last handler repeats for extra calls.

    Each call is split at the first candidate header into the instructions and the payload."""
    calls = []

    def oneshot(prompt, *, timeout=300):
        first = _HEADER_RE.search(prompt)
        cut = first.start() if first else len(prompt)
        calls.append({"prompt": prompt, "instruction": prompt[:cut], "payload": prompt[cut:],
                      "timeout": timeout})
        return handlers[min(len(calls) - 1, len(handlers) - 1)](prompt[cut:])

    oneshot.calls = calls
    return oneshot


class QueueJudgementTests(unittest.TestCase):
    """A QUEUE triage, not a competition: every item is judged alone and nothing is eliminated."""

    def setUp(self):
        for target, value in (("_full_profile", lambda *_a, **_k: "operator profile"),
                              ("list_projects", lambda *_a, **_k: ["wireline"])):
            patcher = mock.patch(f"intel.selection.{target}", value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SELECTION_CHUNKS", None)
        os.environ.pop("SELECTION_HEAT_ITEM_CHARS", None)

    def _run(self, items, handlers, **kwargs):
        fake = _fake_oneshot(handlers)
        kwargs.setdefault("seed", 7)
        result = run_queue_judgement(items, oneshot=fake, **kwargs)
        return result, fake

    def test_every_candidate_lands_in_exactly_one_chunk(self):
        items = _queue_items(400)
        result, fake = self._run(items, [_picks_first(2)], chunks=4)

        rendered = [title for call in fake.calls for title in _rendered(call["payload"])]
        self.assertEqual(len(rendered), 400)
        self.assertEqual(set(rendered), {item.title for item in items})
        self.assertEqual((result.shown, result.pool), (400, 400))

    def test_400_items_make_exactly_four_calls_and_no_fifth(self):
        result, fake = self._run(_queue_items(400), [_picks_first(2)], chunks=4)

        self.assertTrue(result.ok, result.error)
        self.assertEqual(len(fake.calls), 4)          # no final round exists to be a fifth
        self.assertEqual([len(_rendered(c["payload"])) for c in fake.calls], [100, 100, 100, 100])
        for number, call in enumerate(fake.calls, start=1):
            self.assertIn(f"part {number} of 4", call["instruction"])

    def test_the_union_of_every_chunk_is_returned_whole(self):
        # each chunk picks EVERY item it was handed: with no ceiling, all 400 must come back
        result, fake = self._run(_queue_items(400), [_picks_first(100)], chunks=4)

        self.assertEqual(len(fake.calls), 4)
        self.assertEqual(len(result.picks), 400)
        self.assertEqual(len({pick[0].title for pick in result.picks}), 400)
        self.assertEqual([pick[1] for pick in result.picks], list(range(1, 401)))
        self.assertEqual(result.heat_picks, 400)
        self.assertEqual(result.error, "")

    def test_the_remainder_lands_in_the_last_chunk(self):
        _result, fake = self._run(_queue_items(10), [_picks_first(1)], chunks=4)
        self.assertEqual([len(_rendered(c["payload"])) for c in fake.calls], [2, 2, 2, 4])

    def test_one_chunk_when_asked_for_one_or_when_the_pool_is_smaller(self):
        _result, thin = self._run(_queue_items(3), [_picks_first(1)], chunks=4)
        self.assertEqual(len(thin.calls), 1)
        self.assertEqual(len(_rendered(thin.calls[0]["payload"])), 3)

        _result, single = self._run(_queue_items(50), [_picks_first(1)], chunks=1)
        self.assertEqual(len(single.calls), 1)
        self.assertEqual(len(_rendered(single.calls[0]["payload"])), 50)

    def test_seeded_chunks_are_not_score_ordered(self):
        items = _queue_items(400)
        _result, fake = self._run(items, [_picks_first(2)], chunks=4)

        first_chunk = set(_rendered(fake.calls[0]["payload"]))
        top_by_score = {
            item.title
            for item in sorted(items, key=lambda i: i.scores["relevance_to_me"], reverse=True)[:100]
        }
        self.assertEqual(len(first_chunk), 100)
        self.assertNotEqual(first_chunk, top_by_score)
        # and it genuinely reaches the bottom of the pool, not just a near-miss reordering
        self.assertTrue(first_chunk & {item.title for item in items[:100]})

    def test_full_item_text_reaches_the_payload_and_is_clipped_to_item_chars(self):
        item = _item(0)
        item.text = "OPENING-NEEDLE " + ("x" * 900) + " MIDDLE-NEEDLE " + ("y" * 2000) + " TAIL"
        _result, fake = self._run([item], [_picks_first(1)], item_chars=1500)

        payload = fake.calls[0]["payload"]
        self.assertIn("OPENING-NEEDLE", payload)
        self.assertIn("MIDDLE-NEEDLE", payload)   # unreachable at the argv pass' ~186 bytes/item
        self.assertNotIn("TAIL", payload)
        self.assertLess(len(payload), 1500 + 400)

    def test_default_shows_a_4000_character_candidate_uncut(self):
        item = _item(0)
        item.text = "OPENING-NEEDLE " + ("w" * 3973) + " TAIL-NEEDLE"
        self.assertEqual(len(item.text), 4000)
        _result, fake = self._run([item], [_picks_first(1)])
        self.assertIn(item.text, fake.calls[0]["payload"])

    def test_condensed_text_wins_and_the_score_never_leaks(self):
        item = _item(0)
        item.scores = {"relevance_to_me": 8.25}
        item.enrichment = {"condensed": "CONDENSED-NEEDLE"}
        _result, fake = self._run([item], [_picks_first(1)])

        payload = fake.calls[0]["payload"]
        self.assertIn("CONDENSED-NEEDLE", payload)
        self.assertNotIn("Body for candidate 0", payload)
        self.assertNotIn("score=", payload)
        self.assertNotIn("8.25", payload)

    def test_the_cheap_passs_prose_reason_travels_but_its_number_does_not(self):
        item = _item(0)
        item.scores = {"relevance_to_me": 8.25}
        item.provenance = {"relevance_reason": "REASON-NEEDLE: a teardown of a self-hosted stack."}
        _result, fake = self._run([item], [_picks_first(1)])

        payload = fake.calls[0]["payload"]
        self.assertIn("prior note", payload)
        self.assertIn("REASON-NEEDLE", payload)
        self.assertNotIn("8.25", payload)
        self.assertNotIn("score=", payload)

    def test_a_long_reason_is_clipped_and_a_missing_one_leaves_no_label(self):
        noted = _item(0)
        noted.provenance = {"relevance_reason": "REASON-NEEDLE " + ("padding " * 300)}
        bare = _item(1)
        _result, fake = self._run([noted, bare], [_picks_first(1)], chunks=1)

        payload = fake.calls[0]["payload"]
        self.assertEqual(payload.count("prior note"), 1)
        note = next(line for line in payload.splitlines() if line.startswith("prior note"))
        self.assertIn("REASON-NEEDLE", note)
        self.assertLessEqual(len(note), 400 + 40)

    def test_learned_preferences_appear_only_when_supplied(self):
        _result, supplied = self._run(
            _queue_items(4), [_picks_first(1)], chunks=2,
            preferences="DISMISS-NEEDLE: stop sending celebrity gossip threads",
        )
        for call in supplied.calls:
            self.assertIn("LEARNED DISMISS PREFERENCES", call["instruction"])
            self.assertIn("DISMISS-NEEDLE", call["instruction"])

        _result, absent = self._run(_queue_items(4), [_picks_first(1)], chunks=2)
        for call in absent.calls:
            self.assertNotIn("PREFERENCES", call["instruction"])

    def test_braces_in_profile_and_preferences_reach_the_prompt_verbatim(self):
        with mock.patch("intel.selection._full_profile",
                        lambda *_a, **_k: "profile with {braces} and a stray }"):
            _result, fake = self._run(_queue_items(4), [_picks_first(2)], chunks=2,
                                      preferences="dismiss {curly} notes")

        for call in fake.calls:
            prompt = call["prompt"]
            self.assertIn('{"picks":[{"i":N,"tags":["actionable"],"why":"one line"}]}', prompt)
            self.assertIn("profile with {braces} and a stray }", prompt)
            self.assertIn("dismiss {curly} notes", prompt)
            self.assertNotIn("{{", prompt)

    def test_timeout_reaches_every_call(self):
        _result, fake = self._run(_queue_items(8), [_picks_first(1)], chunks=4, timeout=31)
        self.assertEqual(len(fake.calls), 4)
        for call in fake.calls:
            self.assertEqual(call["timeout"], 31)

    def test_every_chunk_failing_fails_closed(self):
        result, fake = self._run(_queue_items(400), [_fails("rate limited")], chunks=4)

        self.assertFalse(result.ok)
        self.assertEqual(result.picks, [])
        self.assertIn("rate limited", result.error)
        self.assertEqual(len(fake.calls), 4)
        self.assertEqual((result.shown, result.pool), (400, 400))

    def test_one_failing_chunk_still_returns_the_others_picks(self):
        items = _queue_items(8)
        with self.assertLogs("intel.selection", level="WARNING") as captured:
            result, fake = self._run(
                items,
                [_picks_first(2), _fails("claude -p exit 1"), _picks_first(2), _picks_first(2)],
                chunks=4,
            )

        self.assertTrue(result.ok, result.error)
        self.assertEqual(len(fake.calls), 4)
        lost = set(_rendered(fake.calls[1]["payload"]))
        self.assertEqual(len(lost), 2)
        self.assertFalse({pick[0].title for pick in result.picks} & lost)
        self.assertEqual(len(result.picks), 6)
        self.assertEqual([pick[1] for pick in result.picks], [1, 2, 3, 4, 5, 6])
        self.assertIn("claude -p exit 1", result.error)
        self.assertEqual(result.shown, 8)
        self.assertTrue(any("judgement chunks failed" in line for line in captured.output))

    def test_unparseable_reply_is_treated_as_a_chunk_failure(self):
        def garbage(_payload):
            return True, "sorry, no JSON here", ""

        result, _fake = self._run(_queue_items(4), [garbage], chunks=2)
        self.assertFalse(result.ok)
        self.assertIn("no parseable picks JSON", result.error)

    def test_empty_pool_is_ok_without_calling_the_model(self):
        result, fake = self._run([], [_picks_first(1)])
        self.assertTrue(result.ok)
        self.assertEqual((result.picks, result.shown, result.pool), ([], 0, 0))
        self.assertEqual(fake.calls, [])

    def test_env_knobs_supply_the_defaults_and_tolerate_garbage(self):
        items = _queue_items(100)
        with mock.patch.dict(os.environ, {"SELECTION_CHUNKS": "2"}):
            _result, fake = self._run(items, [_picks_first(1)])
        self.assertEqual([len(_rendered(c["payload"])) for c in fake.calls], [50, 50])

        with mock.patch.dict(os.environ, {"SELECTION_CHUNKS": "not-a-number"}):
            _result, fake = self._run(items, [_picks_first(1)])
        self.assertEqual(len(fake.calls), 4)          # falls back to DEFAULT_CHUNKS

        with mock.patch.dict(os.environ, {"SELECTION_CHUNKS": "2"}):
            _result, fake = self._run(items, [_picks_first(1)], chunks=5)
        self.assertEqual(len(fake.calls), 5)          # an explicit argument still wins

    def test_env_item_chars_knob_bounds_the_body(self):
        item = _item(0)
        item.text = "HEAD " + ("z" * 5000) + " TAILNEEDLE"
        with mock.patch.dict(os.environ, {"SELECTION_HEAT_ITEM_CHARS": "60"}):
            _result, fake = self._run([item], [_picks_first(1)])
        payload = fake.calls[0]["payload"]
        self.assertIn("HEAD", payload)
        self.assertNotIn("TAILNEEDLE", payload)


class ProfileLoadingTests(unittest.TestCase):
    """The file-based judgement must send the WHOLE operator profile, not the ranking snippet.

    Regression guard: ``load_profile_snippet`` hard-clips at 2,000 characters because it serves the
    cheap offer-ranking call. Reusing it here would cut a full-length profile mid-sentence inside
    the scoring rubric, while the payload being judged sits in a FILE with byte budget to spare.
    """

    def _profile(self, body: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "profile.md"
        path.write_text(body, encoding="utf-8")
        return path

    def test_a_profile_far_past_the_snippet_clip_is_returned_whole(self):
        body = "HEAD-MARKER\n" + ("an interest line worth surfacing\n" * 400) + "TAIL-MARKER\n"
        self.assertGreater(len(body), 2_000, "fixture must exceed the old 2,000-char clip")
        loaded = _full_profile(self._profile(body))
        self.assertIn("HEAD-MARKER", loaded)
        self.assertIn("TAIL-MARKER", loaded)
        self.assertEqual(len(loaded), len(body.strip()))

    def test_the_whole_profile_fits_the_judgement_budget(self):
        body = "x" * 20_000
        loaded = _full_profile(self._profile(body))
        self.assertLessEqual(len(loaded.encode("utf-8")), _JUDGEMENT_PROFILE_MAX_BYTES)
        self.assertEqual(len(loaded), 20_000, "a real-sized profile must not be trimmed at all")

    def test_an_unreadable_profile_degrades_to_empty_not_an_exception(self):
        self.assertEqual(_full_profile(Path("/nonexistent/profile.md")), "")


if __name__ == "__main__":
    unittest.main()
