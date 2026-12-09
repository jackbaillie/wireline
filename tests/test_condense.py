# tests/test_condense.py
import threading
import unittest
from contextlib import closing
from datetime import datetime, timezone
from unittest import mock

from intel import condense
from intel.schema import IntelItem
from intel.llm_backend import ProviderTruncationError
from intel.store import ItemStore


class FakeClient:
    """Records prompts; returns a canned reply. Optionally raises when `fail_on` is in the user prompt."""
    def __init__(self, reply="CONDENSED", fail_on=None):
        self.reply, self.fail_on, self.calls = reply, fail_on, []
    def complete(self, system, user):
        self.calls.append(user)
        if self.fail_on and self.fail_on in user:
            raise RuntimeError("boom")
        return self.reply


def _item(text, iid="x:1", **kw):
    return IntelItem(source="rss", source_kind="rss", native_id=iid,
                     title="t", url="http://e/1", text=text, **kw)


class ShouldCondense(unittest.TestCase):
    def test_long_item_triggers(self):
        self.assertTrue(condense.should_condense(_item("a" * 3001), threshold=3000))

    def test_short_item_skipped(self):
        self.assertFalse(condense.should_condense(_item("a" * 2999), threshold=3000))

    def test_already_condensed_skipped(self):
        it = _item("a" * 5000)
        it.enrichment["condensed"] = "done"
        self.assertFalse(condense.should_condense(it, threshold=3000))


class CondenseCore(unittest.TestCase):
    def test_condense_item_single_pass(self):
        c = condense.Condenser(client=FakeClient(reply="DENSE"))
        self.assertEqual(c.condense_item(_item("a" * 5000)), "DENSE")

    def test_condense_into_writes_enrichment(self):
        c = condense.Condenser(client=FakeClient(reply="DENSE"), model="m")
        it = _item("a" * 5000)
        self.assertTrue(c.condense_into(it))
        self.assertEqual(it.enrichment["condensed"], "DENSE")
        self.assertEqual(it.enrichment["condensed_meta"]["method"], "single")

    def test_condense_store_counts_and_persists(self):
        store = ItemStore(":memory:")
        store.upsert_item(_item("a" * 5000, iid="long:1"))
        store.upsert_item(_item("short", iid="short:1"))
        n = condense.Condenser(client=FakeClient(reply="DENSE")).condense_store(store, concurrency=1)
        self.assertEqual(n, 1)
        condensed = [i.enrichment.get("condensed") for i in store.list_items(limit=10)]
        self.assertIn("DENSE", condensed)
        self.assertEqual(condensed.count("DENSE"), 1)

    def test_mislabelled_session_rows_cannot_reach_condenser(self):
        with closing(ItemStore(":memory:")) as store:
            allowed = _item("public " * 800, iid="allowed")
            blocked = (
                IntelItem("sessions", "rss", "masked-source", "Private", "", text="PRIVATE A " * 800),
                IntelItem("rss", "miner", "masked-kind", "Private", "", text="PRIVATE B " * 800),
            )
            for row in (allowed, *blocked):
                store.upsert_item(row)
            client = FakeClient()
            condenser = condense.Condenser(client=client)
            self.assertEqual(condenser.condense_store(store, concurrency=1), 1)
            self.assertEqual(condenser.last_attempted, 1)
            for row in blocked:
                with self.subTest(source=row.source, source_kind=row.source_kind):
                    self.assertNotIn("condensed", store.get_item(row.id).enrichment)
                    with self.assertRaisesRegex(ValueError, "not eligible for model input"):
                        condenser.condense_item(row)
            self.assertEqual(len(client.calls), 1)
            self.assertNotIn("PRIVATE", client.calls[0])

    def test_condense_store_failure_isolated(self):
        store = ItemStore(":memory:")
        store.upsert_item(_item("a" * 5000, iid="ok:1"))
        store.upsert_item(_item("BADMARK" + "b" * 5000, iid="bad:1"))
        client = FakeClient(reply="DENSE", fail_on="BADMARK")
        n = condense.Condenser(client=client).condense_store(store, concurrency=1)
        self.assertEqual(n, 1)

    def test_condense_store_captures_provider_error(self):
        from intel.llm_backend import ProviderError

        class TerminalClient:
            def complete(self, system, user):
                raise ProviderError("out of credits", status=402, terminal=True)

        store = ItemStore(":memory:")
        for i in range(3):
            store.upsert_item(_item("a" * 5000, iid=f"long:{i}"))
        c = condense.Condenser(client=TerminalClient())
        n = c.condense_store(store, concurrency=1)
        self.assertEqual(n, 0)
        self.assertEqual(c.last_attempted, 3)
        self.assertEqual(c.last_failures, 3)
        self.assertTrue(c.last_provider_error.terminal)

class FromEnv(unittest.TestCase):
    def test_reads_concurrency_and_max_per_run(self):
        env = {"CONDENSE_CONCURRENCY": "8", "CONDENSE_MAX_PER_RUN": "40"}
        with mock.patch.dict("os.environ", env, clear=False):
            c = condense.Condenser.from_env(client=FakeClient())
        self.assertEqual(c.concurrency, 8)
        self.assertEqual(c.max_per_run, 40)

    def test_defaults_when_unset(self):
        # from_env with the knobs absent falls back to the code defaults (4 / 0 = unlimited).
        with mock.patch.dict("os.environ", {}, clear=True):
            c = condense.Condenser.from_env(client=FakeClient())
        self.assertEqual(c.concurrency, 4)
        self.assertEqual(c.max_per_run, 0)

    def test_without_a_client_needs_a_configured_scoring_role(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(condense.Condenser.from_env())
        env = {"SCORING_MODEL": "vendor/cheap-2026-01-01", "LLM_MODEL": "vendor/big-2026-01-01",
               "OPENROUTER_API_KEY": "k"}
        with mock.patch.dict("os.environ", env, clear=True):
            c = condense.Condenser.from_env()
        self.assertEqual(c.client.purpose, "condense")
        self.assertEqual(c.model, "vendor/cheap-2026-01-01")


class PerRunCap(unittest.TestCase):
    """max_per_run bounds a run so a backlog can't eat the timeout; store order is newest-first."""

    def _seed(self, store, n):
        # captured_at ascending by index -> `list_items` (captured_at DESC) returns them reversed.
        for i in range(n):
            store.upsert_item(_item("a" * 5000, iid=f"long:{i}",
                                    captured_at=datetime(2026, 1, 1 + i, tzinfo=timezone.utc)))
        return [f"long:{i}" for i in reversed(range(n))]  # newest-first

    def test_cap_keeps_newest_and_tracks_deferred(self):
        store = ItemStore(":memory:")
        newest_first = self._seed(store, 5)
        c = condense.Condenser(client=FakeClient(reply="DENSE"), max_per_run=2)
        n = c.condense_store(store, concurrency=1)
        self.assertEqual(n, 2)
        self.assertEqual(c.last_attempted, 2)
        self.assertEqual(c.last_deferred, 3)
        condensed = {i.native_id for i in store.list_items(limit=10) if i.enrichment.get("condensed")}
        self.assertEqual(condensed, set(newest_first[:2]))  # only the two newest

    def test_cap_zero_is_unlimited(self):
        store = ItemStore(":memory:")
        self._seed(store, 5)
        c = condense.Condenser(client=FakeClient(reply="DENSE"), max_per_run=0)
        n = c.condense_store(store, concurrency=1)
        self.assertEqual(n, 5)
        self.assertEqual(c.last_deferred, 0)

    def test_cap_not_hit_no_deferral(self):
        store = ItemStore(":memory:")
        self._seed(store, 2)
        c = condense.Condenser(client=FakeClient(reply="DENSE"), max_per_run=5)
        n = c.condense_store(store, concurrency=1)
        self.assertEqual(n, 2)
        self.assertEqual(c.last_deferred, 0)


class IncrementalWrites(unittest.TestCase):
    def test_successes_persist_despite_one_failure(self):
        # Concurrent run: one item's LLM call raises; the others must still land in the store.
        store = ItemStore(":memory:")
        store.upsert_item(_item("a" * 5000, iid="ok:1"))
        store.upsert_item(_item("a" * 5000, iid="ok:2"))
        store.upsert_item(_item("BADMARK" + "b" * 5000, iid="bad:1"))
        c = condense.Condenser(client=FakeClient(reply="DENSE", fail_on="BADMARK"))
        n = c.condense_store(store, concurrency=4)
        self.assertEqual(n, 2)
        self.assertEqual(c.last_failures, 1)
        persisted = {i.native_id: i.enrichment.get("condensed") for i in store.list_items(limit=10)}
        self.assertEqual(persisted["ok:1"], "DENSE")
        self.assertEqual(persisted["ok:2"], "DENSE")
        self.assertIsNone(persisted["bad:1"])

    def test_write_lands_before_all_futures_complete(self):
        # Deterministic proof of incremental (not collect-then-write): the SLOW item's LLM call is
        # gated on the FAST item's write already having landed. No sleeps — the gate is an Event set
        # from inside the FAST upsert (on the calling thread). With collect-then-write this deadlocks
        # until the 5s wait times out and SLOW fails; with incremental writes it completes at once.
        release = threading.Event()
        snapshot: list[int] = []

        class GatedClient:
            def complete(self, system, user):
                if "SLOW" in user:
                    if not release.wait(timeout=5):
                        raise AssertionError("FAST write never landed before SLOW ran")
                    return "SLOW_DONE"
                return "FAST_DONE"

        class GatedStore(ItemStore):
            def upsert_item(self, item):
                res = super().upsert_item(item)
                if item.enrichment.get("condensed") == "FAST_DONE" and not release.is_set():
                    snapshot.append(sum(1 for i in self.list_items(limit=10)
                                        if i.enrichment.get("condensed")))
                    release.set()  # unblock SLOW only AFTER FAST is persisted
                return res

        store = GatedStore(":memory:")
        store.upsert_item(_item("FAST" + "a" * 5000, iid="fast:1"))
        store.upsert_item(_item("SLOW" + "a" * 5000, iid="slow:1"))
        c = condense.Condenser(client=GatedClient())
        n = c.condense_store(store, concurrency=2)
        self.assertEqual(n, 2)
        self.assertTrue(release.is_set())
        self.assertEqual(snapshot, [1])  # exactly FAST was persisted while SLOW was still pending
        persisted = {i.native_id: i.enrichment.get("condensed") for i in store.list_items(limit=10)}
        self.assertEqual(persisted["fast:1"], "FAST_DONE")
        self.assertEqual(persisted["slow:1"], "SLOW_DONE")

    def test_concurrency_defaults_to_instance_field(self):
        # condense_store(concurrency=None) uses the instance field so the runner needs no arg.
        store = ItemStore(":memory:")
        store.upsert_item(_item("a" * 5000, iid="ok:1"))
        c = condense.Condenser(client=FakeClient(reply="DENSE"), concurrency=8)
        self.assertEqual(c.condense_store(store), 1)


class MapReduce(unittest.TestCase):
    def test_chunk_text_splits(self):
        self.assertEqual(condense.chunk_text("abcd", chunk_size=2), ["ab", "cd"])

    def test_map_reduce_path(self):
        client = FakeClient(reply="S")
        c = condense.Condenser(client=client, single_pass_cap=100, chunk_size=100)
        out = c.condense_text("x" * 250)          # 250 > 100 -> 3 chunks + 1 reduce
        self.assertEqual(out, "S")
        self.assertEqual(len(client.calls), 4)

    def test_meta_marks_map_reduce(self):
        c = condense.Condenser(client=FakeClient(reply="S"), single_pass_cap=100, chunk_size=100, model="m")
        it = _item("x" * 250)
        c.condense_into(it)
        self.assertEqual(it.enrichment["condensed_meta"]["method"], "map-reduce")

    def test_failed_reduce_keeps_the_map_work(self):
        # A truncation on the FINAL reduce call used to throw away every chunk summary, so the
        # item stayed a candidate and re-ran the whole map every 12h run. The joined chunk summaries
        # are already a usable condensed artifact — keep them.
        class ReduceFails:
            def __init__(self):
                self.calls = 0

            def complete(self, system, user):
                self.calls += 1
                if self.calls > 3:                 # 3 chunks succeed, the reduce call fails
                    raise ProviderTruncationError("reply truncated at the token ceiling")
                return f"S{self.calls}"

        client = ReduceFails()
        c = condense.Condenser(client=client, single_pass_cap=100, chunk_size=100)
        self.assertEqual(c.condense_text("x" * 250), "S1\n\nS2\n\nS3")
        self.assertEqual(client.calls, 4)

    def test_failed_chunk_still_raises(self):
        # Only the REDUCE is salvageable. A failing map call means whole sections are missing, so
        # that must still surface as a failure (and count an attempt) rather than silently ship a hole.
        c = condense.Condenser(client=FakeClient(reply="S", fail_on="x" * 100),
                               single_pass_cap=100, chunk_size=100)
        with self.assertRaises(RuntimeError):
            c.condense_text("x" * 250)


class AttemptBound(unittest.TestCase):
    """A body the provider can never summarize must stop being retried (it stalls every run)."""

    def test_failure_counts_an_attempt_on_the_item(self):
        store = ItemStore(":memory:")
        bad = _item("a" * 5000, iid="bad:1")
        store.upsert_item(bad)
        c = condense.Condenser(client=FakeClient(fail_on="aaa"))
        self.assertEqual(c.condense_store(store, concurrency=1), 0)
        it = store.get_item(bad.id)
        self.assertEqual(condense.condense_attempts(it), 1)
        self.assertIn("boom", it.enrichment[condense.LAST_ERROR_KEY])

    def test_attempts_accumulate_across_runs_and_then_stop_retrying(self):
        # The count must SURVIVE the store round-trip. upsert_item merges provenance prev-wins, so a
        # counter kept there would freeze at 1 and the bound would never engage.
        store = ItemStore(":memory:")
        bad = _item("a" * 5000, iid="bad:1")
        store.upsert_item(bad)
        client = FakeClient(fail_on="aaa")
        c = condense.Condenser(client=client, max_attempts=3)
        for expected in (1, 2, 3):
            c.condense_store(store, concurrency=1)
            self.assertEqual(condense.condense_attempts(store.get_item(bad.id)), expected)
        calls_after_bound = len(client.calls)
        c.condense_store(store, concurrency=1)                  # 4th run: no longer a candidate
        self.assertEqual(len(client.calls), calls_after_bound)   # zero further provider calls

    def test_max_attempts_zero_means_unlimited(self):
        it = _item("a" * 5000)
        it.enrichment[condense.ATTEMPTS_KEY] = 99
        self.assertFalse(condense.should_condense(it, threshold=3000, max_attempts=3))
        self.assertTrue(condense.should_condense(it, threshold=3000, max_attempts=0))

    def test_success_clears_failure_bookkeeping(self):
        store = ItemStore(":memory:")
        it = _item("a" * 5000, iid="flaky:1")
        it.enrichment[condense.ATTEMPTS_KEY] = 2
        it.enrichment[condense.LAST_ERROR_KEY] = "earlier boom"
        store.upsert_item(it)
        self.assertEqual(condense.Condenser(client=FakeClient(reply="DENSE"))
                         .condense_store(store, concurrency=1), 1)
        got = store.get_item(it.id)
        self.assertEqual(got.enrichment["condensed"], "DENSE")
        self.assertEqual(got.enrichment[condense.ATTEMPTS_KEY], 0)
        self.assertEqual(got.enrichment[condense.LAST_ERROR_KEY], "")


if __name__ == "__main__":
    unittest.main()
