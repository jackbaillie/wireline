from datetime import datetime, timezone

from centre.humanize import clock, duration, rel_time

NOW = datetime(2026, 7, 3, 12, 0, 0, tzinfo=timezone.utc)


def test_rel_time_past_future_missing():
    assert rel_time("2026-07-03T11:57:00+00:00", now=NOW) == "3m ago"
    assert rel_time("2026-07-03T08:48:00+00:00", now=NOW) == "3h 12m ago"
    assert rel_time("2026-07-03T12:41:00+00:00", now=NOW) == "in 41m"
    assert rel_time("2026-07-01T10:00:00+00:00", now=NOW) == "2d 2h ago"
    assert rel_time(None, now=NOW) == "—"
    assert rel_time("garbage", now=NOW) == "—"


def test_duration():
    assert duration("2026-07-03T06:00:01+00:00", "2026-07-03T06:04:09+00:00") == "4m 08s"
    assert duration("2026-07-03T06:00:01+00:00", "2026-07-03T06:00:31+00:00") == "30s"
    assert duration(None, "2026-07-03T06:04:09+00:00") == "—"
    assert duration("2026-07-03T06:04:09+00:00", "2026-07-03T06:00:01+00:00") == "—"


def test_clock():
    assert clock("2026-07-03T06:00:01+00:00") == "Fri 07-03 06:00"
    assert clock(None) == "—"
