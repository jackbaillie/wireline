"""Batch triage: full coverage, fail-closed retry, routing, urgent idempotence and the window."""
import functools
import inspect
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel import llm_backend, triage
from intel.focus import FocusArea, FocusMatch, FocusRegistry
from intel.project_delivery import ProjectTarget
from intel.schema import IntelItem
from intel.store import ItemStore

NOW = datetime(2026, 10, 19, 9, 30, tzinfo=timezone.utc)
AREA = "agentic-coding"
PROJECTS = {"homelab": "Shared tooling and infrastructure.",
            "wireline": "Personal intelligence pipeline."}
REGISTRY = FocusRegistry((
    FocusArea(AREA, "Agentic coding", "Coding workflows", ("Which methods help?",),
              FocusMatch(topic_tags=frozenset({"agents-workflows"}))),
))


def payload_items(payload: str) -> list[dict]:
    """The item objects the model is shown (one JSON object per line under ITEMS)."""
    block = payload.split("## ITEMS", 1)[1].split("\n", 1)[1]
    return [json.loads(line) for line in block.splitlines() if line.startswith("{")]


def card(group, title, *, project, focus_area="", needs_operator=False):
    return {
        "group": group, "identity_key": group, "kind": "Coding workflow", "title": title,
        "what_it_is": f"A thread on {title}; the author says it helps.",
        "proposal": f"Add {title} to the coding-agent workflow so repeated corrections become "
                    "standing rules. The author says it helped; our agents never review corrections.",
        "already_have": "", "evidence_status": "claimed",
        "evidence": "Author report, no measurement.", "project": project,
        "focus_area": focus_area, "needs_operator": needs_operator, "expires_on": None,
        "source_item_ids": [],
    }


class TriageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = ItemStore(self.root / "intel.sqlite3")
        self.addCleanup(self.store.close)
        self.configs = self.root / "configs"
        self.configs.mkdir()
        (self.configs / "projects.json").write_text(json.dumps(PROJECTS))
        (self.configs / "about-me.md").write_text("# About me\n\n## What deserves an interruption\n"
                                                  "Exploits against my stack.\n")
        self.now = NOW
        self.addCleanup(mock.patch.stopall)
        mock.patch("intel.store.utcnow", side_effect=lambda: self.now).start()
        mock.patch.dict(os.environ, {"X_LIST_IDS": "",
                                    "PROJECTS_MAP": str(self.configs / "projects.json")}).start()
        self.projects = self.root / "projects"
        self.todos = {}
        for name in PROJECTS:
            repo = self.projects / name
            (repo / ".git").mkdir(parents=True)
            (repo / "docs").mkdir()
            self.todos[name] = repo / "docs" / "WIRELINE.md"
            self.todos[name].write_text("# TODO\n", encoding="utf-8")
        self.targets = [ProjectTarget(key=f"workstation:{name}", name=name, host="workstation",
                                      root=self.projects) for name in PROJECTS]

    def item(self, name, *, kind="rss", source="rss", score=8, hours=2, brief=None):
        item = IntelItem(source=source, source_kind=kind, native_id=name, title=name,
                         url=f"https://example.test/{name}", summary=f"{name} summary",
                         scores={"relevance_to_me": score},
                         provenance={"topic_tag": "agents-workflows"})
        with mock.patch("intel.store.utcnow", return_value=self.now - timedelta(hours=hours)):
            self.store.upsert_item(item)
            if brief is not None:
                self.store.record_item_analysis(
                    item.id, brief, [], brief_kind="save", source_intent="saved_by_operator",
                    no_result_reason="Context only.",
                )
        return item

    def reply(self, plan, *, proposals=(), urgent=(), drop=(), pushes=()):
        """A model stand-in: ``plan`` maps item title -> (bucket, group)."""
        calls = []

        def call(payload, **kwargs):
            calls.append({"payload": payload, **kwargs})
            shown = payload_items(payload)
            by_title = {entry["title"]: entry["id"] for entry in shown}
            items = [{"id": entry["id"], "bucket": plan[entry["title"]][0],
                      "group": plan[entry["title"]][1], "reason": "why"}
                     for entry in shown if entry["title"] not in drop]

            def cite(entry):
                entry = dict(entry)
                titles = entry.pop("_titles", [])
                return {**entry, "source_item_ids": [by_title[t] for t in titles if t in by_title]}

            cards = [cite(p) for p in proposals]
            urgents = [cite(u) for u in urgent]
            return True, json.dumps({"items": items, "proposals": cards, "urgent": urgents,
                                     "pushes": [cite(p) for p in pushes]}), ""

        return call, calls

    def triage(self, call, **kwargs):
        kwargs.setdefault("project_targets", self.targets)
        kwargs.setdefault("push", mock.Mock())
        return triage.run_triage(self.store, REGISTRY, PROJECTS, now=self.now,
                                 configs=self.configs, call=call, log=lambda *_: None, **kwargs)

    def buckets(self, run_id):
        return {row["item_id"]: row["bucket"] for row in self.store._conn.execute(
            "SELECT item_id, bucket FROM triage_items WHERE run_id = ?", (run_id,))}

    def test_default_call_seam_is_the_llm_backend_with_the_triage_purpose(self):
        default = inspect.signature(triage.run_triage).parameters["call"].default
        self.assertIsInstance(default, functools.partial)
        self.assertIs(default.func, llm_backend.complete)
        self.assertEqual((default.args, default.keywords), ((), {"purpose": "triage"}))

    def test_every_item_bucketed_and_cards_routed_by_owner(self):
        save = self.item("save", kind="x_bookmark", brief="Steps: 1. write a retrospective.")
        ambient = self.item("ambient", score=7)
        news = self.item("news", score=6)
        low = self.item("low", score=3)
        blocked = (
            self.item("disguised-source", source="sessions", kind="x_bookmark", brief="PRIVATE"),
            self.item("disguised-kind", kind="codex", score=10),
        )
        self.store.mark_reference(blocked[1].id)
        self.store._conn.execute(
            "UPDATE items SET source = 'rss' WHERE id = ?", (blocked[0].id,),
        )
        call, calls = self.reply(
            {"save": ("proposal", "retro"), "ambient": ("proposal", "pricing"),
             "news": ("worth_knowing", "news")},
            proposals=[{**card("retro", "Agent retrospectives", project="homelab",
                               focus_area=AREA), "_titles": ["save"]},
                       {**card("pricing", "Usage pricing", project="wireline",
                               needs_operator=True), "_titles": ["ambient"]}],
        )
        result = self.triage(call)

        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(calls[0]), {"payload", "timeout"})
        shown = {entry["title"] for entry in payload_items(calls[0]["payload"])}
        self.assertEqual(shown, {"save", "ambient", "news"})
        self.assertEqual(self.buckets(result["run_id"]),
                         {save.id: "proposal", ambient.id: "proposal", news.id: "worth_knowing"})
        self.assertNotIn(low.id, self.buckets(result["run_id"]))
        self.assertTrue({row.id for row in blocked}.isdisjoint(self.buckets(result["run_id"])))
        self.assertTrue({row.id for row in blocked}.isdisjoint(result["carried"]))
        self.assertEqual(
            triage.select_inputs(
                self.store, since=self.now.isoformat(), until=self.now + timedelta(hours=1),
                carried_ids=[row.id for row in blocked],
            ),
            ([], [], []),
        )
        modes = {p["title"]: p["route_mode"] for p in result["proposals"]}
        self.assertEqual(modes, {"Usage pricing": "manual"})
        # Bookmark proposals wait for the daily brief; other manual cards remain unchanged.
        self.assertEqual(result["automatic"], 0)
        self.assertNotIn("Agent retrospectives", self.todos["homelab"].read_text())
        self.assertNotIn("Usage pricing", self.todos["wireline"].read_text())
        # Focus run bookkeeping remains, but only the non-bookmark proposal becomes a card.
        self.assertIsNotNone(self.store._conn.execute(
            "SELECT id FROM focus_review_runs WHERE area = ? AND mode = 'live'", (AREA,)
        ).fetchone())
        self.assertEqual(self.store.list_focus_proposals(AREA, modes=("live",)), [])
        self.assertEqual([p["title"] for p in self.store.list_focus_proposals("", modes=("live",))],
                         ["Usage pricing"])
        self.assertEqual([r["item_id"] for r in self.store.list_triage_worth_knowing()], [news.id])

    def test_reader_verdict_reaches_the_triage_input(self):
        read = self.item("read", score=7)
        self.item("unread", score=7)
        self.store.record_item_analysis(
            read.id, "A pentest harness that chains tools.", [], brief_kind="summary",
            source_intent="generic_feed", no_result_reason="Context only.",
            item_verdict=json.dumps({"verdict": "proposal", "project": "homelab",
                                     "show_me": True, "lead": "Try the harness."}),
        )
        inputs, _, _ = triage.select_inputs(self.store, since=(NOW - timedelta(days=1)).isoformat(),
                                            until=NOW)
        entries = {i["entry"]["title"]: i["entry"] for i in inputs}
        self.assertEqual(entries["read"]["reader"], {"verdict": "proposal", "project": "homelab",
                                                     "show_me": True, "lead": "Try the harness."})
        self.assertNotIn("reader", entries["unread"])

    def test_unread_long_item_reaches_triage_as_its_whole_condensed_summary(self):
        condensed = "CONDENSED-HEAD " + ("dense point. " * 300) + "CONDENSED-TAIL"
        long = IntelItem(source="rss", source_kind="rss", native_id="long", title="long",
                         url="https://example.test/long", summary="feed teaser",
                         text="RAW " * 3000, scores={"relevance_to_me": 7},
                         enrichment={"condensed": condensed})
        with mock.patch("intel.store.utcnow", return_value=self.now - timedelta(hours=2)):
            self.store.upsert_item(long)
        inputs, _, _ = triage.select_inputs(self.store, since=(NOW - timedelta(days=1)).isoformat(),
                                            until=NOW)
        self.assertEqual([i["entry"]["text"] for i in inputs], [" ".join(condensed.split())])

    def test_show_me_keeps_an_auto_filed_card_in_the_default_view(self):
        self.item("look", score=8)
        self.item("routine", score=8)
        call, _ = self.reply(
            {"look": ("proposal", "look"), "routine": ("proposal", "routine")},
            proposals=[{**card("look", "New bug-finding tool", project="homelab"),
                        "show_me": True, "_titles": ["look"]},
                       {**card("routine", "Routine skill", project="wireline"),
                        "_titles": ["routine"]}],
        )
        result = self.triage(call)

        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual(result["automatic"], 2)
        cards = {p["title"]: self.store.get_inbox_result(p["inbox_result_id"])
                 for p in result["proposals"]}
        self.assertTrue(cards["New bug-finding tool"]["show_me"])
        self.assertFalse(cards["Routine skill"]["show_me"])
        self.assertTrue(all(c["auto_filed"] for c in cards.values()))
        queue = {r["title"] for r in self.store.list_inbox_results(auto_filed=False)}
        filed = {r["title"] for r in self.store.list_inbox_results(auto_filed=True)}
        self.assertEqual(queue, {"New bug-finding tool"})
        self.assertEqual(filed, {"New bug-finding tool", "Routine skill"})
        counts = self.store.count_inbox_results()
        self.assertEqual((counts["all"], counts["auto_filed"]), (1, 2))

    def test_importance_and_check_reach_the_card_with_medium_fallback(self):
        for name in ("breaking", "speculative", "unranked", "odd"):
            self.item(name, score=8)
        call, _ = self.reply(
            {name: ("proposal", name) for name in ("breaking", "speculative", "unranked", "odd")},
            proposals=[
                {**card("breaking", "Harness v0.23", project="homelab"), "importance": "high",
                 "check": "Which agent configs enable browser tools?", "_titles": ["breaking"]},
                {**card("speculative", "Idea", project="homelab"), "importance": "low",
                 "check": "Does anything use it?", "_titles": ["speculative"]},
                {**card("unranked", "Unranked", project="wireline"), "_titles": ["unranked"]},
                {**card("odd", "Odd", project="wireline"), "importance": "urgent",
                 "_titles": ["odd"]},
            ],
        )
        result = self.triage(call)

        self.assertEqual(result["status"], "ok", result["error"])
        cards = {p["title"]: self.store.get_inbox_result(p["inbox_result_id"])
                 for p in result["proposals"]}
        self.assertEqual(
            {title: (c["importance"], c["check_question"]) for title, c in cards.items()},
            {"Harness v0.23": ("high", "Which agent configs enable browser tools?"),
             "Idea": ("low", ""), "Unranked": ("medium", ""), "Odd": ("medium", "")},
        )
        warned = " | ".join(result["warnings"])
        self.assertIn("importance None", warned)
        self.assertIn("importance 'urgent'", warned)
        self.assertIn("check on a low proposal cleared", warned)

    def test_a_card_built_on_a_save_is_show_me_and_stays_so_after_a_refresh(self):
        self.item("bookmark", kind="youtube_save", brief="Steps: 1. write a retrospective.")
        self.item("ambient", score=8)
        call, _ = self.reply(
            {"bookmark": ("proposal", "retro"), "ambient": ("proposal", "skill")},
            proposals=[{**card("retro", "Agent retrospectives", project="homelab"),
                        "show_me": False, "_titles": ["bookmark"]},
                       {**card("skill", "Routine skill", project="wireline"),
                        "show_me": False, "_titles": ["ambient"]}],
        )
        result = self.triage(call)
        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual(result["automatic"], 2)
        cards = {p["title"]: p["inbox_result_id"] for p in result["proposals"]}
        self.assertTrue(self.store.get_inbox_result(cards["Agent retrospectives"])["show_me"])
        self.assertFalse(self.store.get_inbox_result(cards["Routine skill"])["show_me"])
        self.assertEqual({r["title"] for r in self.store.list_inbox_results(auto_filed=False)},
                         {"Agent retrospectives"})

        # A later run refreshes the card from a non-save source; the saved evidence still counts.
        self.now += timedelta(hours=12)
        self.item("followup", score=8, hours=1)
        call, _ = self.reply(
            {"followup": ("proposal", "retro")},
            proposals=[{**card("retro", "Agent retrospectives", project="homelab"),
                        "show_me": False, "_titles": ["followup"]}],
        )
        result = self.triage(call)
        self.assertEqual(result["status"], "ok", result["error"])
        self.assertTrue(self.store.get_inbox_result(cards["Agent retrospectives"])["show_me"])

    def test_missing_id_retries_once_then_fails_closed_and_window_holds(self):
        self.item("kept", kind="x_bookmark", brief="Extraction.")
        self.item("dropped", score=9)
        plan = {"kept": ("proposal", "g"), "dropped": ("worth_knowing", "d")}
        call, calls = self.reply(plan, drop={"dropped"},
                                 proposals=[{**card("g", "Thing", project="homelab"),
                                             "_titles": ["kept"]}])
        failed = self.triage(call)

        self.assertEqual(failed["status"], "failed")
        self.assertEqual(len(calls), 2)
        self.assertIn("rejected", calls[1]["payload"])
        for table in ("focus_proposals", "inbox_results", "triage_items", "triage_urgent_pushes"):
            self.assertEqual(
                self.store._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0, table)
        self.assertEqual(self.store.latest_triage_run()["status"], "failed")

        # The next run re-offers the same window; a complete reply then advances it.
        self.now = NOW + timedelta(hours=11)
        call, calls = self.reply({"kept": ("worth_knowing", "g"),
                                  "dropped": ("worth_knowing", "d")})
        ok = self.triage(call)
        self.assertEqual(ok["status"], "ok", ok["error"])
        self.assertEqual(ok["window_start"], failed["window_start"])
        self.assertEqual(len(payload_items(calls[0]["payload"])), 2)
        self.now = NOW + timedelta(hours=22)
        call, calls = self.reply({})
        later = self.triage(call)
        self.assertEqual(later["window_start"], ok["window_end"])
        self.assertEqual(calls, [])  # nothing new: no model call

    def test_retry_with_complete_reply_succeeds(self):
        self.item("a", score=9)
        complete, _ = self.reply({"a": ("worth_knowing", "a")})
        replies = iter([(True, '{"items": [], "proposals": [], "urgent": []}', ""), None])

        def call(instruction, **kwargs):
            reply = next(replies)
            return reply if reply else complete(instruction, **kwargs)

        result = self.triage(call)
        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual(result["counts"]["worth_knowing"], 1)

    def test_save_cannot_be_ignored(self):
        self.item("save", kind="youtube_save", brief="Extraction.")
        self.item("ambient", score=9)
        call, calls = self.reply({"save": ("ignore", "s"), "ambient": ("ignore", "a")})
        result = self.triage(call)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.buckets(result["run_id"]), {})

    def test_save_without_extraction_waits_for_a_later_run(self):
        save = self.item("save", kind="x_bookmark")
        call, calls = self.reply({})
        first = self.triage(call)
        self.assertEqual((first["status"], first["carried"], calls), ("ok", [save.id], []))

        self.now = NOW + timedelta(hours=72)
        waiting = self.triage(call)
        self.assertEqual(waiting["carried"], [save.id])
        self.assertEqual(calls, [])

        self.store.record_item_analysis(save.id, "Extraction now.", [], brief_kind="save",
                                        source_intent="saved_by_operator",
                                        no_result_reason="Context only.")
        self.now = NOW + timedelta(hours=83)
        call, calls = self.reply({"save": ("worth_knowing", "s")})
        second = self.triage(call)
        self.assertEqual(self.buckets(second["run_id"]), {save.id: "worth_knowing"})
        self.assertIn("Extraction now.", calls[0]["payload"])
        self.assertEqual(second["carried"], [])

    def test_missing_about_me_fails_before_model(self):
        self.item("feed")
        (self.configs / "about-me.md").unlink()
        call = mock.Mock()
        result = self.triage(call)
        self.assertEqual(result["status"], "failed")
        self.assertIn("about-me.md", result["error"])
        call.assert_not_called()

    def test_duplicate_input_ids_reject_the_whole_reply(self):
        self.item("feed")
        complete, _ = self.reply({"feed": ("worth_knowing", "feed")})

        def call(instruction, **kwargs):
            ok, text, error = complete(instruction, **kwargs)
            response = json.loads(text)
            response["items"].append(response["items"][0])
            return ok, json.dumps(response), error

        result = self.triage(call)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.buckets(result["run_id"]), {})

    def test_push_history_covers_sent_pushes_and_every_urgent_attempt(self):
        from intel.topic_push import recent_pushes

        day = NOW.date().isoformat()
        self.store.add_topic_pushes(day, "triage", [("general", "old-general"),
                                                    ("technology", "old-technology"),
                                                    ("general", "never-sent")])
        for ordinal in range(2):
            self.store.claim_topic_push(day, "triage", ordinal)
            self.store.finish_topic_push(day, "triage", ordinal, sent=True)
        for index, state in enumerate(("sent", "failed", "claimed")):
            push_id = self.store.claim_triage_urgent(
                run_id=1, group_key=state, item_ids=[f"source-{index}"], text=f"new-{state}")
            if state != "claimed":
                self.store.settle_triage_urgent(push_id, sent=state == "sent")
        expected = {"old-general", "old-technology", "new-sent", "new-failed", "new-claimed"}
        self.assertEqual({row["text"] for row in recent_pushes(self.store, NOW.date())}, expected)
        context = triage.triage_context(self.store, REGISTRY, PROJECTS,
                                        now=NOW, configs=self.configs)
        self.assertEqual({row["text"] for row in context["recent_pushes"]}, expected)
        self.assertEqual(recent_pushes(self.store, (NOW - timedelta(days=1)).date()), [])

    def test_urgent_pushed_once_with_only_configured_mirrors_and_never_resent(self):
        for name in ("exploit", "outage", "venue", "platform"):
            self.item(name, score=10)
        plan = {name: ("urgent", name) for name in ("exploit", "outage", "venue", "platform")}
        urgent = [{"group": "exploit", "text": "Exploit hits your stack", "home": "security",
                   "_titles": ["exploit"]},
                  {"group": "outage", "text": "Provider outage", "home": "weather",
                   "_titles": ["outage"]},
                  {"group": "venue", "text": "Venue halts withdrawals", "home": "technology",
                   "_titles": ["venue"]},
                  {"group": "platform", "text": "Platform changes API", "home": "technology",
                   "_titles": ["platform"]}]
        sent = []

        def flaky(topic, text):
            if (topic, text.split()[0]) in {("urgent", "Provider"), ("technology", "Venue")}:
                raise TimeoutError("no response")  # may or may not have reached Telegram
            sent.append((topic, text))

        call, _ = self.reply(plan, urgent=urgent)
        first = self.triage(call, push=flaky)
        self.assertEqual(first["status"], "ok", first["error"])
        self.assertEqual((first["urgent_failed"], first["mirror_failed"]), (1, 1))
        self.assertEqual([u["group"] for u in first["urgent"]], ["exploit", "venue", "platform"])
        # A home without mirror_urgent (security) keeps the story in Urgent only; an invalid home
        # still falls back to general.
        self.assertEqual([(topic, text.split()[0]) for topic, text in sent],
                         [("urgent", "Exploit"), ("general", "Provider"), ("urgent", "Venue"),
                          ("urgent", "Platform"), ("technology", "Platform")])
        self.assertEqual(sent[3][1], sent[4][1])
        self.assertIn("https://example.test/exploit", sent[0][1])
        self.assertTrue(any("unknown home 'weather'" in w for w in first["warnings"]))
        rows = "SELECT state, home, home_state FROM triage_urgent_pushes ORDER BY id"
        # A failed mirror never flips its urgent row; a failed urgent send still mirrors.
        expected = [("sent", "security", ""), ("failed", "general", "sent"),
                    ("sent", "technology", "failed"), ("sent", "technology", "sent")]
        self.assertEqual([tuple(r) for r in self.store._conn.execute(rows)], expected)
        # One urgent story is one RECENT PUSHES entry, whatever its mirror did.
        context = triage.triage_context(self.store, REGISTRY, PROJECTS, now=NOW, configs=self.configs)
        self.assertEqual([p["topic"] for p in context["recent_pushes"]], ["urgent"] * 4)

        # Rerun over the same window (e.g. after a crash): nothing is pushed or mirrored again.
        self.store._conn.execute("DELETE FROM triage_runs")
        self.store._conn.commit()
        push = mock.Mock()
        renamed = {title: (bucket, group + "-2") for title, (bucket, group) in plan.items()}
        call, _ = self.reply(renamed, urgent=[{**u, "group": u["group"] + "-2"} for u in urgent])
        second = self.triage(call, push=push)
        self.assertEqual(second["status"], "ok", second["error"])
        push.assert_not_called()
        self.assertEqual([tuple(r) for r in self.store._conn.execute(rows)], expected)

    def test_cli_holds_urgent_without_telegram_and_records_no_send_attempt(self):
        from scripts import triage as cli

        item = self.item("exploit", score=10)
        call, _ = self.reply({"exploit": ("urgent", "exploit")},
                             urgent=[{"group": "exploit", "text": "Affected service",
                                      "home": "technology", "_titles": ["exploit"]}])
        run = functools.partial(triage.run_triage, now=self.now, configs=self.configs, call=call)
        with (
            mock.patch.dict(os.environ, {"INTEL_STATE_DIR": str(self.root), "DIGEST_WEBHOOK_URL": "",
                                         "TELEGRAM_ENABLED": "0", "TRIAGE_GENERAL_PUSHES": "0"}),
            mock.patch("intel.envfile.load_settings"),
            mock.patch("intel.focus.load_focus_registry", return_value=REGISTRY),
            mock.patch("intel.brief_engine.project_routing",
                       return_value=mock.Mock(projects=[], targets=[])),
            mock.patch.object(llm_backend, "configuration_error", return_value=""),
            mock.patch.object(triage, "run_triage", side_effect=run),
            mock.patch("intel.telegram_delivery.send_topic") as send,
            mock.patch("builtins.print") as output,
        ):
            self.assertEqual(cli.main([]), 0)
        send.assert_not_called()
        self.assertTrue(any("urgent_held=1" in args[0] for args, _ in output.call_args_list))
        latest = self.store.latest_triage_run()
        self.assertEqual(latest["status"], "ok")
        self.assertEqual(self.buckets(latest["id"]), {item.id: "urgent"})
        self.assertIn("urgent exploit: held (no Telegram chat or Discord alert webhook)",
                      latest["warnings"])
        self.assertEqual(self.store.recent_triage_urgents(since=NOW.date().isoformat()), [])

    def run_cli_with_telegram(self, telegram_env, discord_error=None):
        """The CLI over one urgent story (home Technology) and one General push, live pushes on.
        Returns ``(exit code, send_message mock, run, Discord urlopen mock)``."""
        from scripts import triage as cli

        self.item("exploit", score=10)
        self.item("harness")
        call, _ = self.reply({"exploit": ("urgent", "exploit"), "harness": ("worth_knowing", "harness")},
                             urgent=[{"group": "exploit", "text": "Affected service @everyone",
                                      "home": "technology", "_titles": ["exploit"]}],
                             pushes=[self.HARNESS])
        run = functools.partial(triage.run_triage, now=self.now, configs=self.configs, call=call)
        env = {"INTEL_STATE_DIR": str(self.root), "TRIAGE_GENERAL_PUSHES": "1",
               "TOPIC_PUSH_ENABLED": "1", "TELEGRAM_ENABLED": "1", "TELEGRAM_BOT_TOKEN": "T",
               "TELEGRAM_FORUM_CHAT_ID": "", "TELEGRAM_CHAT_ID_PUSH": "", "DIGEST_WEBHOOK_URL": "",
               **telegram_env}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch("intel.envfile.load_settings"),
            mock.patch("intel.focus.load_focus_registry", return_value=REGISTRY),
            mock.patch("intel.brief_engine.project_routing",
                       return_value=mock.Mock(projects=[], targets=[])),
            mock.patch.object(llm_backend, "configuration_error", return_value=""),
            mock.patch.object(triage, "run_triage", side_effect=run),
            mock.patch("intel.topic_push._today", return_value=self.now.date()),
            mock.patch("intel.telegram_delivery.send_message", return_value=[1]) as send,
            mock.patch("intel.delivery.urllib.request.urlopen", side_effect=discord_error) as discord,
            mock.patch("builtins.print"),
        ):
            code = cli.main([])
        return code, send, self.store.latest_triage_run(), discord

    WEBHOOK = {"TELEGRAM_ENABLED": "0", "DIGEST_WEBHOOK_URL": "https://discord.invalid/webhook"}

    def test_cli_with_one_push_chat_sends_urgent_there_and_holds_topic_pushes(self):
        code, send, latest, discord = self.run_cli_with_telegram(
            {"TELEGRAM_CHAT_ID_PUSH": "-42", "DIGEST_WEBHOOK_URL": self.WEBHOOK["DIGEST_WEBHOOK_URL"]})
        self.assertEqual((code, latest["status"]), (0, "ok"))
        discord.assert_not_called()
        send.assert_called_once()
        chat, html = send.call_args.args
        self.assertEqual(chat, "-42")
        self.assertTrue(html.startswith("<b>URGENT</b>\n<b>Affected service @everyone</b>"))
        self.assertNotIn("thread_id", send.call_args.kwargs)
        [row] = self.store.recent_triage_urgents(since=NOW.date().isoformat())
        self.assertEqual((row["state"], row["home"], row["home_state"]), ("sent", "technology", ""))
        day = NOW.date().isoformat()
        self.assertEqual([row["state"] for row in self.store.list_topic_pushes(day, day)], ["pending"])

    def test_cli_with_no_telegram_chat_sends_nothing_and_succeeds(self):
        code, send, latest, discord = self.run_cli_with_telegram({})
        self.assertEqual((code, latest["status"]), (0, "ok"))
        send.assert_not_called()
        discord.assert_not_called()
        self.assertIn("urgent exploit: held (no Telegram chat or Discord alert webhook)",
                      latest["warnings"])

    def test_cli_with_only_discord_posts_urgent_once_without_mentions(self):
        code, send, latest, discord = self.run_cli_with_telegram(self.WEBHOOK)
        self.assertEqual((code, latest["status"]), (0, "ok"))
        send.assert_not_called()
        discord.assert_called_once()
        request = discord.call_args.args[0]
        self.assertEqual(request.full_url, self.WEBHOOK["DIGEST_WEBHOOK_URL"])
        payload = json.loads(request.data)
        self.assertTrue(payload["content"].startswith("**URGENT**\nAffected service @everyone"))
        self.assertLessEqual(len(payload["content"]), 2000)
        self.assertEqual(payload["allowed_mentions"], {"parse": []})
        [row] = self.store.recent_triage_urgents(since=NOW.date().isoformat())
        self.assertEqual((row["state"], row["home_state"]), ("sent", ""))

    def test_cli_with_failed_discord_post_marks_urgent_failed_and_exits_1(self):
        code, _, latest, discord = self.run_cli_with_telegram(self.WEBHOOK, discord_error=OSError)
        self.assertEqual((code, latest["status"]), (1, "ok"))
        discord.assert_called_once()
        [row] = self.store.recent_triage_urgents(since=NOW.date().isoformat())
        self.assertNotEqual(row["state"], "sent")
        self.assertTrue(any("urgent exploit: push failed (OSError)" in w for w in latest["warnings"]))

    def test_urgent_without_home_is_mirrored_to_general(self):
        self.item("exploit", score=10)
        call, _ = self.reply({"exploit": ("urgent", "exploit")},
                             urgent=[{"group": "exploit", "text": "Exploit", "_titles": ["exploit"]}])
        push = mock.Mock()
        result = self.triage(call, push=push)
        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual([c.args[0] for c in push.call_args_list], ["urgent", "general"])
        self.assertFalse(any("unknown home" in w for w in result["warnings"]))

    def test_failed_security_urgent_does_not_mirror_or_retry(self):
        self.item("exploit", score=10)
        call, _ = self.reply({"exploit": ("urgent", "exploit")},
                             urgent=[{"group": "exploit", "text": "Affected service",
                                      "home": "security", "_titles": ["exploit"]}])
        push = mock.Mock(side_effect=TimeoutError("no response"))
        first = self.triage(call, push=push)
        self.assertEqual((first["status"], first["urgent_failed"], first["mirror_failed"]),
                         ("ok", 1, 0))
        self.assertEqual([c.args[0] for c in push.call_args_list], ["urgent"])
        # Replay the same window after a crash; a failed main send is still at-most-once.
        self.store._conn.execute("DELETE FROM triage_runs")
        self.store._conn.commit()
        push.reset_mock(side_effect=True)
        replay = self.triage(call, push=push)
        self.assertEqual(replay["status"], "ok", replay["error"])
        push.assert_not_called()
        [row] = self.store.recent_triage_urgents(since=NOW.date().isoformat())
        self.assertEqual((row["state"], row["home"], row["home_state"]), ("failed", "security", ""))

    def test_home_without_mirror_records_no_claimable_mirror(self):
        push_id = self.store.claim_triage_urgent(
            run_id=1, group_key="exploit", item_ids=["source"], text="Affected service",
            home="security")
        self.store.settle_triage_urgent(push_id, sent=True)
        self.assertFalse(self.store.claim_triage_urgent_mirror(push_id))
        self.assertIsNone(self.store.claim_triage_urgent(
            run_id=2, group_key="exploit-again", item_ids=["source"], text="Affected service",
            home="security", mirror=True))
        [row] = self.store.recent_triage_urgents(since=NOW.date().isoformat())
        self.assertEqual((row["state"], row["home"], row["home_state"]), ("sent", "security", ""))

        mirrored = self.store.claim_triage_urgent(
            run_id=3, group_key="outage", item_ids=["other"], text="Outage", home="technology",
            mirror=True)
        self.assertTrue(self.store.claim_triage_urgent_mirror(mirrored))
        self.assertFalse(self.store.claim_triage_urgent_mirror(mirrored))  # claimed once

    def test_topic_sets_follow_the_vocabulary(self):
        from intel import topic_push

        self.assertEqual(topic_push.HOME_TOPICS, ("general", "technology", "security"))
        self.assertEqual(topic_push.MIRROR_TOPICS, ("general", "technology"))
        self.assertEqual(topic_push.PUSH_TOPICS, ("general", "technology"))
        rules = triage._topic_rules()
        self.assertIn('"general", "technology"', rules)
        self.assertNotIn('"security"', rules.split("Homes", 1)[1].split("\n", 1)[0])

    # --- General/topic pushes -----------------------------------------------------------

    def general_env(self, *, live):
        """Knobs, today's date and a Telegram stand-in; returns the sent ``(topic, html)`` list."""
        mock.patch.dict(os.environ, {"TRIAGE_GENERAL_PUSHES": "1" if live else "0",
                                     "TOPIC_PUSH_ENABLED": "1"}).start()
        mock.patch("intel.topic_push._today", side_effect=lambda: self.now.date()).start()
        mock.patch("intel.topic_push.telegram_delivery.TelegramConfig.from_env",
                   return_value=mock.Mock(forum_chat="-100")).start()
        sent = []
        mock.patch("intel.topic_push.telegram_delivery.send_topic",
                   side_effect=lambda topic, html, config=None: sent.append((topic, html)) or 1
                   ).start()
        return sent

    def sent_push(self, day, source, topic, text):
        self.store.add_topic_pushes(day, source, [(topic, text)])
        self.store.claim_topic_push(day, source, 0)
        self.store.finish_topic_push(day, source, 0, sent=True)

    HARNESS = {"topic": "general", "text_md": "Harness X ships memory\n- detail",
               "_titles": ["harness"]}

    def test_shadow_records_general_pushes_and_sends_nothing(self):
        sent = self.general_env(live=False)
        harness = self.item("harness")
        call, _ = self.reply({"harness": ("worth_knowing", "harness")}, pushes=[self.HARNESS])
        result = self.triage(call)

        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual(sent, [])
        day = NOW.date().isoformat()
        self.assertEqual(self.store.list_topic_pushes(day, day), [])
        [run] = self.store.triage_general_outputs(day, day)
        self.assertEqual(run["mode"], "shadow")
        self.assertEqual(run["pushes"], [{"topic": "general", "item_ids": [harness.id],
                                          "text_md": "Harness X ships memory\n- detail"}])

        # Repeat context: sent pushes always; in shadow, also earlier shadow runs' pushes.
        self.sent_push(day, "triage", "technology", "Sent push")
        texts = {shadow: {row["text"] for row in triage.triage_context(
            self.store, REGISTRY, PROJECTS, now=NOW, configs=self.configs,
            shadow=shadow)["recent_pushes"]} for shadow in (True, False)}
        self.assertEqual(texts[True], {"Sent push", "Harness X ships memory\n- detail"})
        self.assertEqual(texts[False], {"Sent push"})

    def test_live_pushes_sent_once_across_reruns(self):
        sent = self.general_env(live=True)
        self.item("harness")
        call, _ = self.reply({"harness": ("worth_knowing", "harness")}, pushes=[self.HARNESS])
        first = self.triage(call)
        self.assertEqual(first["status"], "ok", first["error"])
        self.assertEqual(first["general_errors"], [])
        self.assertEqual([topic for topic, _ in sent], ["general"])

        # A rerun finds nothing new: no model call and no second send.
        call, calls = self.reply({})
        self.assertEqual(self.triage(call)["status"], "ok")
        self.assertEqual((calls, len(sent)), ([], 1))

        # The evening run on the same date sends only its own push.
        self.now = NOW + timedelta(hours=10, minutes=45)
        self.item("founder")
        call, _ = self.reply({"founder": ("worth_knowing", "founder")},
                             pushes=[{"topic": "technology", "text_md": "Founder hits 10k MRR\n- x",
                                      "_titles": ["founder"]}])
        evening = self.triage(call)
        self.assertEqual(evening["status"], "ok", evening["error"])
        self.assertEqual([topic for topic, _ in sent], ["general", "technology"])
        day = NOW.date().isoformat()
        self.assertEqual([(r["source"], r["topic"], r["state"])
                          for r in self.store.list_topic_pushes(day, day)],
                         [("triage", "general", "sent"), ("triage", "technology", "sent")])
        from intel import topic_push

        delivery, errors = topic_push.deliver(self.store, day, "triage", no_deliver=False)
        self.assertEqual((delivery["sent"], errors, len(sent)), (0, [], 2))

    def test_push_topics_outside_the_push_topics_reject_the_reply(self):
        self.general_env(live=False)
        self.item("market", score=9)
        for topic in ("markets", "security", "urgent"):
            with self.subTest(topic=topic):
                call, calls = self.reply(
                    {"market": ("worth_knowing", "market")},
                    pushes=[{"topic": topic, "text_md": "Exchange changes fees\n- detail",
                             "_titles": ["market"]}])
                result = self.triage(call)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(len(calls), 2)
                self.assertIn(f"push topic '{topic}'", result["error"])
        self.assertEqual(self.store.triage_general_outputs("2026-01-01", "2026-12-31"), [])


def setUpModule():
    # These tests model the project host as this host; never depend on the machine's hostname.
    # Assigned, not mock-patched: some tests call mock.patch.stopall().
    from intel import project_delivery

    unittest.addModuleCleanup(setattr, project_delivery, "LOCAL_HOST", project_delivery.LOCAL_HOST)
    project_delivery.LOCAL_HOST = "workstation"


if __name__ == "__main__":
    unittest.main()
