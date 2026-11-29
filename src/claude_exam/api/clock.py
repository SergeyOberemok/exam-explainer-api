"""The time every stored timestamp is taken from (records, jobs, rounds)."""

from datetime import datetime, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
