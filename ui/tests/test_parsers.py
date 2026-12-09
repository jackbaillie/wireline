"""Parsers over synthetic systemd 255 output (list-timers JSON, show, journal JSON)."""
import json

from centre.ops import parsers

TIMERS_JSON = json.dumps([
    {"next": 1783093604669150, "left": 1783093604669150, "last": 1783093544660466,
     "passed": 1963104642546, "unit": "cache-sweep.timer", "activates": "cache-sweep.service"},
    {"next": None, "last": 0, "unit": "dead.timer", "activates": "dead.service"},
])

SHOW_OK = """Result=success
NRestarts=0
ExecMainStartTimestamp=Fri 2026-07-03 06:00:01 UTC
ExecMainExitTimestamp=Fri 2026-07-03 06:04:09 UTC
ExecMainStatus=0
Id=wireline-collect.service
Description=Wireline collect
ActiveState=inactive
SubState=dead"""

JOURNAL = "\n".join([
    json.dumps({"MESSAGE": "Deactivated successfully.", "PRIORITY": "6",
                "__REALTIME_TIMESTAMP": "1783058649603868"}),
    json.dumps({"MESSAGE": "Failed with result 'exit-code'.", "PRIORITY": "3",
                "__REALTIME_TIMESTAMP": "1783058649603869"}),
    "not json",
])


def test_parse_timers():
    rows = parsers.parse_timers(TIMERS_JSON)
    assert rows[0]["unit"] == "cache-sweep.timer"
    assert rows[0]["next"].startswith("2026-")          # µs epoch -> ISO
    assert rows[1]["next"] is None and rows[1]["last"] is None


def test_parse_timers_garbage():
    assert parsers.parse_timers("nope") == []
    assert parsers.parse_timers("") == []


def test_show_and_status_ok():
    svc = parsers.service_status(parsers.parse_show(SHOW_OK))
    assert svc["unit"] == "wireline-collect.service"
    assert svc["last_start"] == "2026-07-03T06:00:01+00:00"
    assert svc["exit_status"] == 0
    assert parsers.classify(svc) == "ok"


def test_classify_failures():
    base = parsers.service_status(parsers.parse_show(SHOW_OK))
    assert parsers.classify({**base, "active_state": "failed"}) == "fail"
    assert parsers.classify({**base, "result": "exit-code"}) == "fail"
    assert parsers.classify({**base, "exit_status": 1}) == "fail"
    assert parsers.classify({**base, "n_restarts": 2}) == "warn"


def test_parse_journal():
    lines = parsers.parse_journal(JOURNAL)
    assert len(lines) == 2                               # bad line skipped
    assert lines[0]["message"] == "Deactivated successfully."
    assert lines[1]["priority"] == 3
    assert lines[0]["at"].startswith("2026-")
