"""Tests for the model usage rollup (src/intel/usage_report.py)."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel import usage_report


def _row(*, ts: str, purpose: str = "scorer", role: str = "scoring",
         model: str | None = "vendor/cheap-2026-01-01", backend: str = "api",
         provider: str = "openrouter", billing: str = "api_key", ok: bool = True,
         prompt: int | None = 100, completion: int | None = 50, cost: float | None = 0.001,
         duration: float = 1.5) -> dict:
    return {
        "timestamp": ts, "role": role, "purpose": purpose, "backend": backend,
        "provider": provider, "model": model, "billing": billing, "ok": ok,
        "duration_s": duration, "max_tokens": 4096, "prompt_tokens": prompt,
        "completion_tokens": completion, "cost": cost,
    }


def _cli_row(**kw) -> dict:
    return _row(backend="cli", provider="claude", billing="subscription", prompt=None,
                completion=None, cost=None, **kw)


def _write_log(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class LoadRowsTests(unittest.TestCase):
    def test_since_filter_and_malformed_lines_skipped(self):
        now = datetime(2026, 7, 9, 12, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "u.jsonl"
            old = _row(ts=(now - timedelta(days=2)).isoformat())
            new = _row(ts=now.isoformat(), purpose="condense")
            log.write_text(
                json.dumps(old) + "\n" + "NOT JSON\n" + '{"no_timestamp": 1}\n'
                + json.dumps(new) + "\n", encoding="utf-8")
            all_rows = usage_report.load_rows(log)
            self.assertEqual(len(all_rows), 2)
            recent = usage_report.load_rows(log, since=now - timedelta(hours=1))
            self.assertEqual([r["purpose"] for r in recent], ["condense"])

    def test_missing_log_returns_empty(self):
        self.assertEqual(usage_report.load_rows(Path("/nonexistent/u.jsonl")), [])

    def test_default_path_is_the_backend_meter(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "meter.jsonl"
            _write_log(log, [_row(ts="2026-07-09T10:00:00+00:00")])
            with mock.patch.dict("os.environ", {"LLM_USAGE_LOG": str(log)}):
                self.assertEqual(len(usage_report.load_rows()), 1)


class AggregateTests(unittest.TestCase):
    TS = "2026-07-09T10:00:00+00:00"

    def test_by_purpose_sums_and_sorts_by_cost_desc(self):
        rows = [
            _row(ts=self.TS, purpose="condense", cost=0.0005),
            _row(ts=self.TS, purpose="scorer", cost=0.002),
            _row(ts=self.TS, purpose="scorer", cost=0.003, prompt=200, completion=80),
        ]
        agg = usage_report.aggregate(rows, by="purpose")
        self.assertEqual([k for k, _ in agg], ["scorer", "condense"])
        scorer = dict(agg)["scorer"]
        self.assertEqual(scorer["calls"], 2)
        self.assertEqual(scorer["prompt_tokens"], 300)
        self.assertEqual(scorer["completion_tokens"], 130)
        self.assertAlmostEqual(scorer["cost"], 0.005)
        self.assertAlmostEqual(scorer["seconds"], 3.0)

    def test_uncosted_failed_and_subscription_calls_are_counted(self):
        rows = [_row(ts=self.TS, cost=0.001), _row(ts=self.TS, cost=None, ok=False),
                _cli_row(ts=self.TS)]
        agg = dict(usage_report.aggregate(rows, by="purpose"))["scorer"]
        self.assertEqual((agg["calls"], agg["costed_calls"], agg["failed"], agg["subscription"]),
                         (3, 1, 1, 1))
        self.assertAlmostEqual(agg["cost"], 0.001)

    def test_role_backend_and_model_groupings(self):
        rows = [_row(ts=self.TS), _cli_row(ts=self.TS, purpose="brief", role="analysis",
                                           model=None)]
        self.assertEqual(sorted(k for k, _ in usage_report.aggregate(rows, by="role")),
                         ["analysis", "scoring"])
        self.assertEqual(sorted(k for k, _ in usage_report.aggregate(rows, by="backend")),
                         ["api · openrouter", "cli · claude"])
        self.assertEqual(sorted(k for k, _ in usage_report.aggregate(rows, by="model")),
                         ["?", "vendor/cheap-2026-01-01"])

    def test_by_day_sorts_chronologically(self):
        rows = [_row(ts="2026-07-09T10:00:00+00:00"), _row(ts="2026-07-08T10:00:00+00:00")]
        agg = usage_report.aggregate(rows, by="day")
        self.assertEqual([k for k, _ in agg], ["2026-07-08", "2026-07-09"])

    def test_unknown_grouping_raises(self):
        with self.assertRaises(ValueError):
            usage_report.aggregate([], by="nope")


class RunSummaryTests(unittest.TestCase):
    def test_summary_line_includes_purposes_and_total(self):
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "u.jsonl"
            _write_log(log, [
                _row(ts=now.isoformat(), purpose="scorer", cost=0.002),
                _row(ts=now.isoformat(), purpose="condense", cost=0.0005),
                _cli_row(ts=now.isoformat(), purpose="brief", role="analysis"),
                _row(ts=(now - timedelta(hours=5)).isoformat(), purpose="scorer", cost=9.0),
            ])
            line = usage_report.run_summary_line(since=now - timedelta(minutes=5), path=log)
        self.assertTrue(line.startswith("model usage this run: "))
        self.assertIn("scorer 1x $0.0020", line)
        self.assertIn("condense 1x $0.0005", line)
        self.assertIn("brief 1x cost n/a", line)
        self.assertIn("total 3x $0.0025+?", line)
        self.assertNotIn("9.0", line)  # pre-run spend excluded

    def test_no_rows_in_window_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "u.jsonl"
            _write_log(log, [_row(ts="2026-07-01T00:00:00+00:00")])
            self.assertIsNone(usage_report.run_summary_line(
                since=datetime.now(timezone.utc), path=log))


class FetchKeyUsageTests(unittest.TestCase):
    def _mock_response(self, body: dict):
        cm = mock.MagicMock()
        cm.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
        return cm

    def test_parses_data_payload(self):
        body = {"data": {"usage": 7.5, "limit": 10, "limit_remaining": 2.5}}
        with mock.patch("urllib.request.urlopen", return_value=self._mock_response(body)):
            out = usage_report.fetch_openrouter_key_usage("k")
        self.assertEqual(out["usage"], 7.5)
        self.assertEqual(out["limit"], 10)

    def test_key_resolution(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(RuntimeError):
                usage_report.fetch_openrouter_key_usage()
        with mock.patch.dict("os.environ", {"LLM_PROVIDER": "openai", "LLM_API_KEY": "oa"},
                             clear=True):
            with self.assertRaises(RuntimeError):
                usage_report.fetch_openrouter_key_usage()
        body = {"data": {"usage": 1.0}}
        with mock.patch.dict("os.environ", {"LLM_API_KEY": "or"}, clear=True), \
             mock.patch("urllib.request.urlopen",
                        return_value=self._mock_response(body)) as urlopen:
            usage_report.fetch_openrouter_key_usage()
        self.assertEqual(urlopen.call_args.args[0].get_header("Authorization"), "Bearer or")

    def test_unexpected_body_raises(self):
        with mock.patch("urllib.request.urlopen", return_value=self._mock_response({"error": "x"})):
            with self.assertRaises(RuntimeError):
                usage_report.fetch_openrouter_key_usage("k")


class FormatTests(unittest.TestCase):
    def test_missing_limit_warns_loudly(self):
        live = {"usage": 20.0, "usage_daily": 0.5, "usage_monthly": 12.0,
                "limit": None, "limit_reset": "monthly"}
        out = usage_report.format_live_key(live, attributed=0.25)
        self.assertIn("limit NOT SET", out)
        self.assertIn("month $12.0000", out)
        self.assertIn("Attributed in window: $0.2500", out)

    def test_configured_limit_shown_without_warning(self):
        live = {"usage_monthly": 2.0, "limit": 10.0, "limit_remaining": 8.0,
                "limit_reset": "monthly"}
        out = usage_report.format_live_key(live, attributed=0.1)
        self.assertIn("limit $10.0000/monthly", out)
        self.assertIn("remaining $8.0000", out)
        self.assertNotIn("NOT SET", out)

    def test_report_table(self):
        ts = "2026-07-09T10:00:00+00:00"
        agg = usage_report.aggregate([_row(ts=ts), _row(ts=ts, cost=None),
                                      _cli_row(ts=ts, purpose="brief")], by="purpose")
        lines = usage_report.format_report(agg, by="purpose").splitlines()
        self.assertTrue(lines[0].startswith("purpose"))
        self.assertIn("(1 without cost)", lines[1])
        self.assertIn("n/a", lines[2])
        self.assertTrue(lines[-1].startswith("TOTAL"))


class CliTests(unittest.TestCase):
    def test_json_output_shape(self):
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "u.jsonl"
            _write_log(log, [_row(ts=now.isoformat(), purpose="scorer", cost=0.002)])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = usage_report.cli_main(["--days", "1", "--log", str(log), "--json",
                                            "--by", "role"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["by"], "role")
        self.assertEqual(out["groups"][0]["key"], "scoring")
        self.assertEqual(out["total"]["calls"], 1)
        self.assertIsNone(out["live"])

    def test_text_output_with_empty_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "u.jsonl"
            _write_log(log, [_row(ts="2026-01-01T00:00:00+00:00")])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = usage_report.cli_main(["--hours", "1", "--log", str(log)])
        self.assertEqual(rc, 0)
        self.assertIn("no logged calls in this window", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
