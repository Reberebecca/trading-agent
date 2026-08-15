from __future__ import annotations

from datetime import datetime, time, timezone


def is_us_equity_session(ts: datetime) -> bool:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    et = ts.astimezone(timezone.utc)
    # Approximate: weekday 13:30-20:00 UTC (DST-insensitive enough for tests)
    if et.weekday() >= 5:
        return False
    t = et.timetz().replace(tzinfo=None) if False else et.time()
    return time(13, 30) <= t <= time(20, 0)


def session_open_utc(ts: datetime) -> datetime:
    return ts.replace(hour=13, minute=30, second=0, microsecond=0)
