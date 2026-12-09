import tempfile
import unittest
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel import newsletter
from intel.brief_engine import load_state
from intel.schema import IntelItem
from intel.store import ItemStore


def _item(iid, score, condensed="dense signal here", captured_at=None):
    it = IntelItem(source="rss", source_kind="rss", native_id=iid, title="T " + iid, url="http://e/" + iid)
    it.scores["relevance_to_me"] = score
    it.enrichment["condensed"] = condensed
    if captured_at is not None:
        it.captured_at = captured_at
    return it


def _days_ago(days):
    return datetime.now(timezone.utc) - timedelta(days=days)


def _store(*items):
    s = ItemStore(":memory:")
    for it in items:
        s.upsert_item(it)
    return s


def _status(store, item):
    got = store.get_item(item.id)
    return got.status if got else None


def _noop_log(*a, **k):
    pass


# Realistic-length output in the editorial story shape. The shape gate requires the distinctive
# section/headline/relevance/source markers and at least 300 characters.
_FAKE_NEWSLETTER = (
    "## New in the past 24 hours\n\n"
    "1. **Package registry makes two-factor sign-in mandatory for publishers**\n\n"
    "The registry will require two-factor sign-in for every publisher account from next month. "
    "Accounts without it lose publish rights until they enrol.\n\n"
    "**Why you care:** This changes the supply-chain risk for every package the operator's "
    "projects publish or depend on.\n\n"
    "Source: [registry announcement](http://e/a)\n\n"
    "2. **Anthropic publishes a one-million-token agent context window**\n\n"
    "Anthropic released Claude Opus 4.8 with a one-million-token context window. The release "
    "also reports a 30-point gain on SWE-bench Verified.\n\n"
    "**Why you care:** The context increase is directly relevant to long-running agent workflows.\n\n"
    "Source: [release notes](http://e/b)\n\n"
    "## Still relevant\n\n"
    "1. **CI runner patch closes unauthenticated remote-code execution**\n\n"
    "Version 4.8.1 fixes CVE-2026-1234 in the runner's job endpoint. Unpatched public runners "
    "remain reachable without authentication.\n\n"
    "**Why you care:** Public CI infrastructure in active projects should be checked against 4.8.1.\n\n"
    "Source: [security advisory](http://e/c)\n\n"
    "## Worth acting on today\n\n"
    "- Audit public CI runners for version 4.8.1 or later.\n"
    "- Enable two-factor sign-in on every package publisher account.\n"
)


def _run_ok(prompt, **_kwargs):
    return True, _FAKE_NEWSLETTER, ""


def _run_fail(prompt, **_kwargs):
    return False, "", "LLM API rate-limited (HTTP 429; transient)"


def _run_garbage_rc0(prompt, **_kwargs):
    # a known failure mode: the agent printed its own API error as final text, exit 0;
    # the backend's error-shape gate turns that into a failure before synthesis sees it
    return False, "", "claude -p returned an error as its final text: API call failed after 3 retries"


@contextmanager
def _synth():
    """Swap ``run_newsletter``'s default model seam for a recording stand-in."""
    synth = mock.Mock(return_value=(True, _FAKE_NEWSLETTER, ""))
    with mock.patch.dict(newsletter.run_newsletter.__kwdefaults__, {"call": synth}):
        yield synth


class Select(unittest.TestCase):
    def test_floor_cap_ledger_order(self):
        items = [_item("a", 8), _item("b", 6), _item("c", 3), _item("d", 9)]
        picks = newsletter.select_for_newsletter(items, {items[0].id: {}}, floor=6, cap=2)
        self.assertEqual([p.native_id for p in picks], ["d", "b"])  # a ledgered, c below floor, top-2 by score


class RecencyDecay(unittest.TestCase):
    """Re-scored old bookmarks at high relevance can flood an edition over today's items.
    Fix: ORDER by a decayed score (raw rel still gates ELIGIBILITY)."""

    def test_old_high_rel_sorts_below_fresh_with_decay_enabled(self):
        old = _item("old", 9, captured_at=_days_ago(30))
        fresh = _item("fresh", 7, captured_at=_days_ago(0))
        picks = newsletter.select_for_newsletter([old, fresh], {}, floor=6, cap=10,
                                                  recency_half_life_days=7)
        self.assertEqual([p.native_id for p in picks], ["fresh", "old"])

    def test_decay_disabled_falls_back_to_pure_relevance(self):
        old = _item("old", 9, captured_at=_days_ago(30))
        fresh = _item("fresh", 7, captured_at=_days_ago(0))
        picks = newsletter.select_for_newsletter([old, fresh], {}, floor=6, cap=10,
                                                  recency_half_life_days=0)
        self.assertEqual([p.native_id for p in picks], ["old", "fresh"])

    def test_eligibility_floor_uses_raw_relevance_not_decayed(self):
        # `old`'s decayed score falls well under the floor once decayed, but eligibility must stay
        # on RAW relevance — decay changes ORDER only, never who gets in (a quiet run must still
        # surface an old-but-eligible item).
        old = _item("old", 6.5, captured_at=_days_ago(60))
        fresh = _item("fresh", 8, captured_at=_days_ago(0))
        picks = newsletter.select_for_newsletter([old, fresh], {}, floor=6, cap=10,
                                                  recency_half_life_days=7)
        self.assertEqual({p.native_id for p in picks}, {"old", "fresh"})
        self.assertEqual([p.native_id for p in picks], ["fresh", "old"])  # still reordered, not excluded

    def test_naive_captured_at_treated_as_utc(self):
        old = _item("old", 9)
        old.captured_at = _days_ago(30).replace(tzinfo=None)   # naive, no tzinfo
        fresh = _item("fresh", 7, captured_at=_days_ago(0))
        picks = newsletter.select_for_newsletter([old, fresh], {}, floor=6, cap=10,
                                                  recency_half_life_days=7)
        self.assertEqual([p.native_id for p in picks], ["fresh", "old"])


class RunNewsletter(unittest.TestCase):
    def test_skips_below_min(self):
        posts = []
        a = _item("a", 8)
        store = _store(a)
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook",
            post=lambda *a, **k: posts.append(a), call=_run_ok, state_path=":none:")
        self.assertEqual(res["posted"], 0)
        self.assertEqual(posts, [])
        self.assertEqual(_status(store, a), "raw")

    def test_returns_blocks_and_picks_without_marking_or_persisting(self):
        """run_newsletter alone stops at synthesis/shape-gate/optional Discord
        post — it never writes the ledger, stamps items delivered, or persists the centre copy.
        That is finalize_newsletter's job, called only after a real delivery attempt succeeds."""
        state = {}
        a, b = _item("a", 8), _item("b", 7)
        store = _store(a, b)
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url=None,
            call=_run_ok, state_path=":none:", _state=state)
        self.assertEqual(res["items"], 2)
        self.assertEqual(len(res["picks"]), 2)
        self.assertEqual(res["discord_sent"], 0)
        # nothing marked/persisted yet
        self.assertEqual(state, {})
        self.assertEqual(store.list_newsletters(), [])
        self.assertEqual(_status(store, a), "raw")
        self.assertEqual(_status(store, b), "raw")

    def test_run_then_finalize_marks_and_delivers(self):
        posts, state = [], {}
        a, b = _item("a", 8), _item("b", 7)
        store = _store(a, b)
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook",
            post=lambda url, content="", *, embeds=None: posts.append(url) or 204,
            call=_run_ok, state_path=":none:", _state=state)
        self.assertGreaterEqual(res["posted"], 1)
        self.assertEqual(res["discord_sent"], res["posted"])
        newsletter.finalize_newsletter(store, res["picks"], res["blocks"], title="",
                                       state_path=":none:", log=_noop_log, _state=state)
        # "mark only on success" contract: both selected items are now recorded in the ledger
        self.assertIn(a.id, state)
        self.assertIn(b.id, state)
        self.assertEqual(_status(store, a), "delivered")
        self.assertEqual(_status(store, b), "delivered")

    def test_synthesis_failure_unmarked(self):
        posts = []
        a, b = _item("a", 8), _item("b", 7)
        store = _store(a, b)
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook",
            post=lambda *a, **k: posts.append(a) or 204, call=_run_fail, state_path=":none:")
        self.assertEqual(res["posted"], 0)
        self.assertEqual(posts, [])
        self.assertEqual(_status(store, a), "raw")
        self.assertEqual(_status(store, b), "raw")

    def test_discord_post_failure_unmarked(self):
        """run_newsletter never marks on its own now, but a partial/failed Discord post must still
        surface as posted=0/discord_sent=0 and leave ``blocks``/``picks`` intact for the caller."""
        state = {}
        a, b = _item("a", 8), _item("b", 7)
        store = _store(a, b)

        def boom(*args, **kwargs):
            raise RuntimeError("discord down")

        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook",
            post=boom, call=_run_ok, state_path=":none:", _state=state)
        self.assertEqual(res["posted"], 0)
        self.assertEqual(res["discord_sent"], 0)
        self.assertEqual(state, {})
        self.assertEqual(store.list_newsletters(), [])
        self.assertEqual(_status(store, a), "raw")
        self.assertEqual(_status(store, b), "raw")

    def test_rc0_error_text_not_posted_not_marked(self):
        """Agent error text with rc 0 must never reach any channel."""
        posts, state = [], {}
        a, b = _item("a", 8), _item("b", 7)
        store = _store(a, b)
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook",
            post=lambda *a, **k: posts.append(a) or 204, call=_run_garbage_rc0,
            state_path=":none:", _state=state)
        self.assertEqual(res["posted"], 0)
        self.assertEqual(posts, [])
        self.assertEqual(res["blocks"], [])     # fanout gets nothing
        self.assertIn("error", res)             # runner alerts on this
        self.assertEqual(state, {})             # ledger NOT poisoned -> retried next run
        self.assertEqual(_status(store, a), "raw")
        self.assertEqual(_status(store, b), "raw")

    def test_marks_are_timestamped(self):
        state = {}
        store = _store(_item("a", 8), _item("b", 7))
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook",
            post=lambda *a, **k: 204, call=_run_ok, state_path=":none:", _state=state)
        newsletter.finalize_newsletter(store, res["picks"], res["blocks"], title="",
                                       state_path=":none:", log=_noop_log, _state=state)
        self.assertTrue(all(v.get("at") for v in state.values()))

    def test_success_marks_selected_store_items_delivered_without_regressing_higher_status(self):
        a, b, c = _item("a", 8), _item("b", 7), _item("c", 5)
        already_actioned = _item("done", 9)
        already_actioned.status = "actioned"
        store = _store(a, b, c, already_actioned)
        state = {}
        try:
            res = newsletter.run_newsletter(
                store, floor=6, cap=3, min_items=2, webhook_url=None,
                post=lambda *a, **k: self.fail("no Discord post expected without a webhook"),
                call=_run_ok, state_path=":none:", _state=state)
            self.assertEqual(res["items"], 3)
            newsletter.finalize_newsletter(store, res["picks"], res["blocks"], title="",
                                           state_path=":none:", log=_noop_log, _state=state)
            self.assertEqual(set(state), {a.id, b.id, already_actioned.id})
            self.assertEqual(store.get_item(a.id).status, "delivered")
            self.assertEqual(store.get_item(b.id).status, "delivered")
            self.assertEqual(store.get_item(c.id).status, "raw")
            self.assertEqual(store.get_item(already_actioned.id).status, "actioned")
        finally:
            store.close()

    def test_failure_and_skip_paths_do_not_mark_store_items_delivered(self):
        failed_a, failed_b = _item("fail-a", 8), _item("fail-b", 7)
        failing_store = _store(failed_a, failed_b)
        try:
            newsletter.run_newsletter(
                failing_store, floor=6, cap=10, min_items=2, webhook_url=None,
                post=lambda *a, **k: self.fail("failed synthesis must not post"),
                call=_run_fail, state_path=":none:")
            self.assertEqual(failing_store.get_item(failed_a.id).status, "raw")
            self.assertEqual(failing_store.get_item(failed_b.id).status, "raw")
        finally:
            failing_store.close()

        skipped = _item("skip", 8)
        skipped_store = _store(skipped)
        try:
            newsletter.run_newsletter(
                skipped_store, floor=6, cap=10, min_items=2, webhook_url=None,
                post=lambda *a, **k: self.fail("below-min skip must not post"),
                call=_run_ok, state_path=":none:")
            self.assertEqual(skipped_store.get_item(skipped.id).status, "raw")
        finally:
            skipped_store.close()


class Finalize(unittest.TestCase):
    def test_persists_marks_ledger_and_stamps_delivered_exactly_once(self):
        state = {}
        a, b = _item("a", 8), _item("b", 7)
        store = _store(a, b)
        try:
            blocks = ["## Cat\n\n- bullet [source](http://e/a)"]
            newsletter.finalize_newsletter(store, [a, b], blocks, title="Daily Brief — X",
                                           state_path=":none:", log=_noop_log, _state=state)
            self.assertEqual(set(state), {a.id, b.id})
            self.assertTrue(all(v["status"] == "newslettered" for v in state.values()))
            self.assertTrue(all(v.get("at") for v in state.values()))
            self.assertEqual(state[a.id]["title"], a.title)
            self.assertEqual(_status(store, a), "delivered")
            self.assertEqual(_status(store, b), "delivered")
            rows = store.list_newsletters(with_body=True)
            self.assertEqual(len(rows), 1)                      # persisted exactly once
            self.assertEqual(rows[0]["title"], "Daily Brief — X")
            self.assertIn("[source](", rows[0]["body_md"])
        finally:
            store.close()

    def test_persist_failure_still_marks_ledger_but_leaves_items_unstamped(self):
        """Preserve the old persisted-gate semantics: a store failure still marks the ledger (so the
        run doesn't loop re-synthesizing the same picks) but leaves item status untouched (no
        delivery surface actually exists for it)."""
        state = {}
        a = _item("a", 8)
        store = _store(a)

        def boom(*args, **kwargs):
            raise RuntimeError("db down")
        store.add_newsletter = boom

        newsletter.finalize_newsletter(store, [a], ["body"], title="T",
                                       state_path=":none:", log=_noop_log, _state=state)
        self.assertIn(a.id, state)
        self.assertEqual(state[a.id]["status"], "newslettered")
        self.assertEqual(_status(store, a), "raw")   # not stamped delivered — persist failed
        store.close()


class ShapeGate(unittest.TestCase):
    def test_real_newsletter_passes(self):
        self.assertTrue(newsletter.looks_like_newsletter(_FAKE_NEWSLETTER))

    def test_inline_project_relevance_passes_without_a_labelled_take(self):
        sample = (
            "## New in the past 24 hours\n\n"
            "1. **Audit agents recover contest vulnerabilities**\n\n"
            "ReviewKit, an AI smart-contract auditing tool, reported finding 20 of 25 "
            "confirmed bugs in a completed lending-protocol audit contest. Its multi-agent "
            "review approach could be worth comparing with Orchard's auditing workflow.\n\n"
            "Source: [published results](https://example.com/results)\n"
        )
        self.assertTrue(newsletter.looks_like_newsletter(sample))
        short = (
            "## New in the past 24 hours\n\n"
            "1. **ReviewKit publishes contest results**\n\n"
            "ReviewKit, an AI contract auditor, reports 20 of 25 contest bugs found. "
            "Its agent workflow could inform Orchard's audit tooling.\n\n"
            "Source: [results](https://example.com/results)\n"
        )
        self.assertTrue(newsletter.looks_like_newsletter(short))
        for broken in (
            sample.replace("## New in the past 24 hours", "## Unknown section"),
            sample.replace("1. **Audit agents recover contest vulnerabilities**", "Unstructured text"),
            sample.replace("[published results](https://example.com/results)", "No source"),
        ):
            with self.subTest(broken=broken):
                self.assertFalse(newsletter.looks_like_newsletter(broken))

    def test_garbage_rejected(self):
        for bad in ("API call failed after 3 retries: [Errno 32] Broken pipe",
                    "", "Sorry, I could not complete this task.",
                    "one line " * 60):                     # long but structureless single line
            self.assertFalse(newsletter.looks_like_newsletter(bad), bad[:40])


class PromptStructure(unittest.TestCase):
    def test_material_includes_published_and_captured_dates(self):
        item = _item("dated", 8, captured_at=datetime(2026, 7, 26, 8, 30, tzinfo=timezone.utc))
        item.published_at = datetime(2026, 7, 25, 21, 15, tzinfo=timezone.utc)
        prompt = newsletter.build_newsletter_prompt([item])
        self.assertIn("published: 2026-07-25T21:15:00+00:00", prompt)
        self.assertIn("captured: 2026-07-26T08:30:00+00:00", prompt)

    def test_runtime_operator_context_is_optional_and_compact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "profile.md"
            projects = root / "projects.json"
            profile.write_text(
                "Example interests: lunar teacups and cardboard observatories.",
                encoding="utf-8",
            )
            projects.write_text(
                '{"project-atlas": "catalogs lunar teacups", "_comment": "ignored", '
                '"atlas-path": "/tmp/project-atlas"}',
                encoding="utf-8",
            )
            with (
                mock.patch.object(newsletter, "DEFAULT_PROFILE", profile),
                mock.patch.object(newsletter, "DEFAULT_PROJECTS", projects),
            ):
                prompt = newsletter.build_newsletter_prompt([_item("a", 8)])
        self.assertIn("OPERATOR CONTEXT", prompt)
        self.assertIn("lunar teacups and cardboard observatories", prompt)
        self.assertIn("project-atlas: catalogs lunar teacups", prompt)
        self.assertNotIn("_comment", prompt)
        self.assertNotIn("/tmp/project-atlas", prompt)

    def test_missing_operator_context_degrades_silently(self):
        missing = Path(tempfile.mkdtemp()) / "missing"
        with (
            mock.patch.object(newsletter, "DEFAULT_PROFILE", missing / "profile.md"),
            mock.patch.object(newsletter, "DEFAULT_PROJECTS", missing / "projects.json"),
        ):
            prompt = newsletter.build_newsletter_prompt([_item("a", 8)])
        self.assertNotIn("\n\nOPERATOR CONTEXT —", prompt)
        self.assertIn("Items for today's newsletter", prompt)


class Backlog(unittest.TestCase):
    def test_marks_eligible_and_idempotent(self):
        s = _store(_item("a", 8), _item("b", 6), _item("c", 3))
        with tempfile.TemporaryDirectory() as d:
            state_path = Path(d) / "newsletter.json"
            n = newsletter.mark_existing_backlog(s, floor=6, state_path=state_path)
            self.assertEqual(n, 2)  # a,b are >=6; c is below floor
            saved = load_state(state_path)
            eligible = {it.id for it in s.list_items(limit=100) if newsletter._rel(it) >= 6}
            self.assertEqual(set(saved), eligible)
            # idempotent: a second call marks nothing new
            self.assertEqual(newsletter.mark_existing_backlog(s, floor=6, state_path=state_path), 0)


class Persistence(unittest.TestCase):
    def test_posted_newsletter_is_stored(self):
        store = _store(_item("a", 8), _item("b", 7))
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook", title="Daily Brief — X",
            post=lambda *a, **k: 204, call=_run_ok, state_path=":none:")
        newsletter.finalize_newsletter(store, res["picks"], res["blocks"], title="Daily Brief — X",
                                       state_path=":none:", log=_noop_log)
        rows = store.list_newsletters(with_body=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["title"], "Daily Brief — X")
        self.assertIn("[registry announcement](", rows[0]["body_md"])  # editorial markdown persists
        self.assertEqual(store.get_newsletter(rows[0]["id"])["id"], rows[0]["id"])

    def test_failed_synthesis_stores_nothing(self):
        store = _store(_item("a", 8), _item("b", 7))
        newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook",
            post=lambda *a, **k: 204, call=_run_garbage_rc0, state_path=":none:")
        self.assertEqual(store.list_newsletters(), [])


class DiscordOptional(unittest.TestCase):
    def test_no_webhook_still_synthesizes_persists_and_marks(self):
        # Discord is optional: no webhook must NOT kill the newsletter —
        # blocks still return (the email/TG fanout), and once finalized the brief persists, the
        # ledger marks, and the picked items are delivered because newsletter inclusion is now a
        # primary surface.
        posts = []
        state_path = Path(tempfile.mkdtemp()) / "nl.json"
        a, b = _item("a", 8), _item("b", 7)
        store = _store(a, b)
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2,
            post=lambda *a, **k: posts.append(a), call=_run_ok, state_path=state_path)
        self.assertEqual(posts, [])                          # no Discord call attempted
        self.assertEqual(res["posted"], 0)
        self.assertTrue(res["blocks"])                       # fanout material still returned
        self.assertEqual(len(store.list_newsletters()), 0)   # not finalized yet
        newsletter.finalize_newsletter(store, res["picks"], res["blocks"], title="Daily Brief",
                                       state_path=state_path, log=_noop_log)
        self.assertEqual(len(store.list_newsletters()), 1)   # centre Today page has it
        self.assertEqual(_status(store, a), "delivered")
        self.assertEqual(_status(store, b), "delivered")
        marked = load_state(state_path)
        self.assertEqual(len(marked), 2)                     # ledger marked -> idempotent
        store.close()


class BriefsMode(unittest.TestCase):
    def _save(self, nid, kind):
        return IntelItem(
            source="operator", source_kind=kind, native_id=nid,
            title=f"Saved reference {nid}", url=f"http://e/{nid}",
            scores={"relevance_to_me": 1},
        )

    def test_mislabelled_rows_never_enter_raw_or_brief_mode_prompts(self):
        public = _item("public", 8)
        blocked = (
            IntelItem("sessions", "x_bookmark", "masked-source", "PRIVATE TITLE A",
                      "https://example.test/a", text="PRIVATE BODY A", scores={"relevance_to_me": 9}),
            IntelItem("rss", "miner", "masked-kind", "PRIVATE TITLE B",
                      "https://example.test/b", text="PRIVATE BODY B", scores={"relevance_to_me": 9}),
        )
        with closing(_store(public, *blocked)) as store:
            store.add_brief(public.id, "PUBLIC BRIEF")
            for row in blocked:
                store.add_brief(row.id, "PRIVATE BRIEF")
            history = {
                row.id: {"status": "newslettered", "at": datetime.now(timezone.utc).isoformat(),
                         "title": row.title}
                for row in blocked
            }
            for mode in ("0", "1"):
                with self.subTest(from_briefs=mode), mock.patch.dict(
                    "os.environ", {"NEWSLETTER_FROM_BRIEFS": mode},
                ):
                    call = mock.Mock(side_effect=_run_ok)
                    result = newsletter.run_newsletter(
                        store, min_items=1, include_saves=True, state_path=":none:", call=call,
                    )
                    self.assertEqual([it.id for it in result["picks"]], [public.id])
                    call.assert_called_once()
                    self.assertNotIn("PRIVATE", call.call_args.args[0])
                    if mode == "0":
                        call.reset_mock()
                        newsletter.run_newsletter(
                            store, min_items=1, include_saves=True, _state=history, call=call,
                        )
                        call.assert_called_once()
                        self.assertNotIn("PRIVATE", call.call_args.args[0])

    def test_brief_mode_does_not_reuse_blocked_story_primary(self):
        blocked = IntelItem("sessions", "x_bookmark", "masked-primary", "Private", "")
        folded = self._save("folded", "x_bookmark")
        now = datetime.now(timezone.utc).isoformat()
        with closing(_store(blocked, folded)) as store:
            store.add_brief(folded.id, "Private text copied from the primary.")
            store._conn.execute(
                "INSERT INTO item_stories (item_id, story_id, folded_into, assigned_at) "
                "VALUES (?, ?, ?, ?)",
                (folded.id, "story:test", blocked.id, now),
            )
            call = mock.Mock()
            with mock.patch.dict("os.environ", {"NEWSLETTER_FROM_BRIEFS": "1"}):
                result = newsletter.run_newsletter(
                    store, min_items=1, include_saves=True, state_path=":none:", call=call,
                )
            self.assertEqual(result["picks"], [])
            call.assert_not_called()

    def test_selects_only_briefs_since_last_edition_and_uses_brief_material(self):
        new = _item("new", 2, condensed="headline fallback must not be used")
        old = _item("old", 9)
        unbriefed = _item("unbriefed", 10)
        store = _store(new, old, unbriefed)
        store.add_brief(new.id, "Persisted brief detail with the facts needed for synthesis.")
        store.add_brief(old.id, "Old persisted detail.")
        cutoff = datetime.now(timezone.utc) - timedelta(hours=1)
        store._conn.execute(
            "UPDATE briefs SET created_at = ? WHERE item_id = ?",
            ((cutoff - timedelta(minutes=1)).isoformat(), old.id),
        )
        state = {
            "prior-edition": {
                "status": "newslettered", "at": cutoff.isoformat(), "title": "Prior edition marker",
            },
        }
        try:
            with (
                mock.patch.dict("os.environ", {"NEWSLETTER_FROM_BRIEFS": "1"}),
                _synth() as synth,
            ):
                result = newsletter.run_newsletter(
                    store, floor=99, cap=10, min_items=1, state_path=Path(":none:"), _state=state,
                )
            self.assertEqual([item.native_id for item in result["picks"]], ["new"])
            prompt = synth.call_args.args[0]
            self.assertIn("Persisted brief detail with the facts needed", prompt)
            self.assertNotIn("headline fallback must not be used", prompt)
            self.assertNotIn("Old persisted detail", prompt)
        finally:
            store.close()

    def test_missing_brief_material_falls_back_to_condensed_material(self):
        item = _item("fallback", 8, condensed="condensed fallback survives")
        prompt = newsletter.build_newsletter_prompt([item], briefs={item.id: None})
        self.assertIn("material: condensed fallback survives", prompt)

    def test_brief_material_is_truncated_at_a_word_boundary(self):
        item = _item("long", 8)
        prompt = newsletter.build_newsletter_prompt(
            [item], briefs={item.id: ("briefword " * 80) + "unwanted-tail"},
        )
        material = prompt.split("  material: ", 1)[1].split("\n  link:", 1)[0]
        self.assertLessEqual(len(material), 601)
        self.assertTrue(material.endswith("…"))
        self.assertNotIn("unwanted-tail", material)

    def test_all_save_kinds_bypass_cap_and_prompt_has_labelled_saved_section_with_knob_on(self):
        # NEWSLETTER_INCLUDE_SAVES=1 is the escape hatch: the earlier include-saves behavior, unchanged.
        ordinary_a = _item("ordinary-a", 9)
        ordinary_b = _item("ordinary-b", 8)
        saves = [
            self._save("x", "x_bookmark"),
            self._save("playlist", "youtube_save"),
        ]
        store = _store(ordinary_a, ordinary_b, *saves)
        for item in (ordinary_a, ordinary_b, *saves):
            store.add_brief(item.id, f"Full persisted brief for {item.native_id}.")
        try:
            with (
                mock.patch.dict("os.environ", {"NEWSLETTER_FROM_BRIEFS": "1"}),
                _synth() as synth,
            ):
                result = newsletter.run_newsletter(
                    store, cap=1, min_items=1, state_path=Path(":none:"), _state={},
                    include_saves=True,
                )
            self.assertEqual(len(result["picks"]), 3)
            self.assertEqual(
                {item.source_kind for item in result["picks"][1:]},
                {"x_bookmark", "youtube_save"},
            )
            prompt = synth.call_args.args[0]
            self.assertIn("## Saved by you", prompt)
            self.assertIn("Deliberate saves (all required):", prompt)
            self.assertIn("saved origin: X bookmark", prompt)
            self.assertIn("saved origin: YouTube playlist save", prompt)
        finally:
            store.close()

    def test_saves_are_excluded_by_default_and_left_unledgered(self):
        """Deliberate saves are already known to the reader, so they stay out of the newsletter.

        A save must leave no trace in the edition AND none in the ledger — an unledgered save stays
        eligible if NEWSLETTER_INCLUDE_SAVES is ever flipped back on, instead of having been silently
        consumed by an edition that never mentioned it."""
        ordinary = _item("ordinary", 9)
        saves = [
            self._save("x", "x_bookmark"),
            self._save("playlist", "youtube_save"),
        ]
        store = _store(ordinary, *saves)
        for item in (ordinary, *saves):
            store.add_brief(item.id, f"Full persisted brief for {item.native_id}.")
        state = {}
        try:
            with (
                mock.patch.dict("os.environ", {"NEWSLETTER_FROM_BRIEFS": "1"}),
                _synth() as synth,
            ):
                result = newsletter.run_newsletter(
                    store, cap=10, min_items=1, state_path=Path(":none:"), _state=state,
                )
            self.assertEqual([item.native_id for item in result["picks"]], ["ordinary"])
            prompt = synth.call_args.args[0]
            self.assertNotIn("## Saved by you", prompt)
            self.assertNotIn("Deliberate saves", prompt)
            self.assertNotIn("saved origin", prompt)
            for save in saves:
                self.assertNotIn(save.title, prompt)
            # base system prompt emitted unmodified (no "required saved section" rewrite)
            self.assertIn("Use these sections, in this order, and no others:", prompt)
            newsletter.finalize_newsletter(
                store, result["picks"], result["blocks"], title="Daily Brief",
                state_path=Path(":none:"), log=_noop_log, _state=state,
            )
            self.assertEqual(set(state), {ordinary.id})
        finally:
            store.close()

    def test_ordinary_ranking_and_cap_survive_the_save_exclusion(self):
        high = _item("high", 9)
        mid = _item("mid", 7)
        low = _item("low", 3)
        save = self._save("x", "x_bookmark")
        store = _store(high, mid, low, save)
        for item in (high, mid, low, save):
            store.add_brief(item.id, f"Full persisted brief for {item.native_id}.")
        try:
            ordinary, saves, briefs = newsletter.select_briefed_for_newsletter(store, {}, cap=2)
            self.assertEqual([item.native_id for item in ordinary], ["high", "mid"])
            self.assertEqual(saves, [])
            self.assertEqual(set(briefs), {high.id, mid.id})   # briefs fetched for picks only
        finally:
            store.close()

    def test_excluded_saves_no_longer_seed_ordinary_dedup(self):
        """``seed_items`` empties with the saves: an ordinary story may not be dropped as a
        near-duplicate of a save that isn't in the edition at all."""
        twin_title = "Anthropic ships million token agent context window"
        ordinary = _item("collide", 8)
        ordinary.title = twin_title
        save = self._save("saved-collide", "x_bookmark")
        save.title = twin_title
        store = _store(ordinary, save)
        for item in (ordinary, save):
            store.add_brief(item.id, f"Full persisted brief for {item.native_id}.")
        try:
            ordinary_picks, saves, _ = newsletter.select_briefed_for_newsletter(store, {}, cap=10)
            self.assertEqual([item.native_id for item in ordinary_picks], ["collide"])
            self.assertEqual(saves, [])
            # knob on: today's behavior — the seeded save swallows its ordinary twin
            with_saves_ordinary, with_saves, _ = newsletter.select_briefed_for_newsletter(
                store, {}, cap=10, include_saves=True,
            )
            self.assertEqual(with_saves_ordinary, [])
            self.assertEqual([item.native_id for item in with_saves], ["saved-collide"])
        finally:
            store.close()

    def test_condensed_path_excludes_saves_too(self):
        """The condensed-item selector (NEWSLETTER_FROM_BRIEFS=0) never disagrees with the briefs path."""
        ordinary = _item("ordinary", 8)
        saves = [self._save("x", "x_bookmark"),
                 self._save("playlist", "youtube_save")]
        for save in saves:
            save.scores["relevance_to_me"] = 9
        items = [ordinary, *saves]
        picks = newsletter.select_for_newsletter(items, {}, floor=6, cap=10)
        self.assertEqual([item.native_id for item in picks], ["ordinary"])
        with_saves = newsletter.select_for_newsletter(items, {}, floor=6, cap=10, include_saves=True)
        self.assertEqual({item.native_id for item in with_saves},
                         {"ordinary", "x", "playlist"})

    def test_knob_off_uses_condensed_floor_and_material(self):
        low = _item("low", 2, condensed="low condensed material")
        high = _item("high", 8, condensed="selected condensed material")
        store = _store(low, high)
        store.add_brief(low.id, "brief mode would make this eligible")
        store.add_brief(high.id, "brief text must not replace condensed material")
        try:
            with (
                mock.patch.dict("os.environ", {"NEWSLETTER_FROM_BRIEFS": "0"}),
                _synth() as synth,
            ):
                result = newsletter.run_newsletter(
                    store, floor=6, cap=10, min_items=1, state_path=Path(":none:"), _state={},
                )
            self.assertEqual([item.native_id for item in result["picks"]], ["high"])
            prompt = synth.call_args.args[0]
            self.assertIn("selected condensed material", prompt)
            self.assertNotIn("brief text must not replace condensed material", prompt)
            self.assertNotIn("brief mode would make this eligible", prompt)
        finally:
            store.close()


class StoryDedup(unittest.TestCase):
    """Exact titles deduplicate across editions; normalized near-duplicates collapse within a run."""

    def _entry(self, title, *, days_ago=1.0):
        at = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat(timespec="seconds")
        return {"status": "newslettered", "at": at, "title": title}

    def _titled(self, nid, score, title, kind="rss"):
        return IntelItem(source="rss", source_kind=kind, native_id=nid, title=title,
                         url="http://e/" + nid, scores={"relevance_to_me": score})

    def test_cross_run_exact_title_repost_is_skipped(self):
        # yesterday's ledger covered the story; today it reposts from another source with a fresh id
        story = "Example Labs npm Package Backdoored to Steal Private Keys"
        a = self._titled("a", 8, story)
        dup = self._titled("b", 9, story, kind="hackernews")            # same headline, new source/id
        fresh = self._titled("c", 7, "Anthropic ships Claude Opus 5 with big context")
        picks = newsletter.select_for_newsletter(
            [a, dup, fresh], {"old": self._entry(story)}, floor=6, cap=10)
        self.assertEqual([p.native_id for p in picks], ["c"])          # both reposts suppressed

    def test_within_run_exact_title_dedup_keeps_highest_relevance(self):
        story = "Code Assistant Uploaded Entire Git Repositories to Its Vendor"
        lo = self._titled("lo", 6, story)
        hi = self._titled("hi", 9, story, kind="hackernews")
        picks = newsletter.select_for_newsletter([lo, hi], {}, floor=6, cap=10)
        self.assertEqual([p.native_id for p in picks], ["hi"])         # dedup after the score sort

    def test_within_run_reworded_near_duplicate_keeps_highest_decayed_score(self):
        lower = self._titled(
            "lower", 7, "@example_author Moonmoth launches Origami Log app for cardboard observatories",
        )
        higher = self._titled(
            "higher", 9, "Moonmoth launches Origami Log web app for cardboard observatories",
            kind="hackernews",
        )
        picks = newsletter.select_for_newsletter([lower, higher], {}, floor=6, cap=10)
        self.assertEqual([item.native_id for item in picks], ["higher"])

    def test_within_run_non_duplicate_titles_both_survive(self):
        model = self._titled("model", 9, "OpenAI releases GPT 6 reasoning model")
        release = self._titled("release", 8, "Kubernetes 1.40 ships sidecar container upgrades")
        picks = newsletter.select_for_newsletter([model, release], {}, floor=6, cap=10)
        self.assertEqual([item.native_id for item in picks], ["model", "release"])

    def test_generic_titles_are_not_collapsed(self):
        # distinct tweets with generic stubs must NOT merge (the false-positive guard). Saves are
        # admitted here (include_saves=True) so the assertion is about title collapsing, not about
        # the NEWSLETTER_INCLUDE_SAVES=0 exclusion tested in BriefsMode.
        t1 = self._titled("t1", 8, "(tweet)", kind="x_bookmark")
        t2 = self._titled("t2", 7, "(tweet)", kind="x_bookmark")
        picks = newsletter.select_for_newsletter([t1, t2], {}, floor=6, cap=10, include_saves=True)
        self.assertEqual(sorted(p.native_id for p in picks), ["t1", "t2"])

    def test_dedup_window_expired_entry_does_not_suppress(self):
        story = "Vendor confirms file-transfer zero-day flaw behind shutdown"
        a = self._titled("a", 8, story)
        picks = newsletter.select_for_newsletter(
            [a], {"old": self._entry(story, days_ago=30)}, floor=6, cap=10, dedup_days=10)
        self.assertEqual([p.native_id for p in picks], ["a"])          # 30d > 10d window

    def test_prompt_lists_already_covered_titles(self):
        prompt = newsletter.build_newsletter_prompt(
            [_item("a", 8)], recent_titles=["Example Labs npm compromise"])
        self.assertIn("ALREADY COVERED", prompt)
        self.assertIn("Example Labs npm compromise", prompt)

    def test_run_newsletter_stores_titles_for_dedup(self):
        state = {}
        store = _store(_item("a", 8), _item("b", 7))
        res = newsletter.run_newsletter(
            store, floor=6, cap=10, min_items=2, webhook_url="http://hook",
            post=lambda *a, **k: 204, call=_run_ok, state_path=":none:", _state=state)
        newsletter.finalize_newsletter(store, res["picks"], res["blocks"], title="",
                                       state_path=":none:", log=_noop_log, _state=state)
        self.assertTrue(all(v.get("title") for v in state.values()))   # title stamped -> future dedup


if __name__ == "__main__":
    unittest.main()
