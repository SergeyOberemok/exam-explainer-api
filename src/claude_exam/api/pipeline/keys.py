"""Whether a question's stored step results are current, by their input keys
(`step_key.py`): one rule for every step.

A step's result is current when the key stored with it equals the key of the messages
the step would send today, built from the question and the upstream results as they
are stored now: the same inputs the job's step reads (`batch.run_step`). So a changed
prompt, catalog, chapter, story or upstream result makes it outdated, and nothing has
to be bumped by hand. Pure: it works on records already read, so the job
(`stages.is_current`), the backfills (`PipelineService.backfill`) and the reports share it.
What each step stores and expects is in the step table (`steps.STEPS`).
"""

from typing import Literal

from claude_exam.api.pipeline.records import Records
from claude_exam.api.pipeline.steps import STEPS, step
from claude_exam.api.schemas.jobs import JobStage

State = Literal["current", "outdated", "missing"]

# Where each step's key is stored: the record (a `Records` field) and the field path.
KEY_FIELD: dict[str, tuple[str, str]] = {name: (s.record, s.key_path) for name, s in STEPS.items()}


def _has_result(stage: JobStage, records: Records) -> bool:
    return bool(step(stage).result(records))


def stored_key(stage: JobStage, records: Records) -> str | None:
    """The input key stored with `stage`'s result (None: no result, or no key)."""
    if not _has_result(stage, records):
        return None
    record_name, path = KEY_FIELD[stage]
    value = getattr(records, record_name) or {}
    for name in path.split("."):
        value = (value or {}).get(name)
    return value


def expected_key(stage: JobStage, doc: dict, records: Records) -> str | None:
    """The input key `stage` would have if it ran today (None when it can't run: an
    input it needs is missing, or its builder refuses the question). A chained step
    (the resolution, the play-out) has none while the step it continues is not current."""
    found = step(stage)
    if found.chained and not is_current(found.needs, doc, records):
        return None
    return found.expected(doc, records)


def is_current(stage: JobStage, doc: dict, records: Records) -> bool:
    """Whether `stage`'s stored result was written from today's inputs. A seed story
    record and its beat are current as they are (they were written by hand), and so is
    the frame of a seed record with a beat."""
    seed = (records.story or {}).get("origin") == "seed"
    seed_beat = seed and bool((records.story or {}).get("beat"))
    if (stage == "story" and seed) or (stage in ("beat", "frame") and seed_beat):
        return True
    stored = stored_key(stage, records)
    return stored is not None and stored == expected_key(stage, doc, records)


def state(stage: JobStage, doc: dict, records: Records) -> State:
    """ "missing" without a stored result, else "current" or "outdated"."""
    if not _has_result(stage, records):
        return "missing"
    return "current" if is_current(stage, doc, records) else "outdated"
