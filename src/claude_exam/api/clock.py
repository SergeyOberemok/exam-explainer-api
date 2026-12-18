"""The time every stored timestamp is taken from (records, jobs, rounds)."""

from datetime import datetime, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(when: datetime | None) -> str:
    """`when` as ISO 8601 UTC ending in `Z` ("" for None). MongoDB gives stored times back
    without a zone; they are UTC."""
    if when is None:
        return ""
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
