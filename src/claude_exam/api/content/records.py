"""What the pipeline's stored records say about a question, read safely: every function takes
the record as a dict (or None) and answers with a default when it is missing, malformed or
written for an older text of the question."""

from collections.abc import Iterable

from claude_exam.api.catalogs.kinds import has_chapters, has_domain_chapters
from claude_exam.api.catalogs.objectives import known as known_objective
from claude_exam.api.catalogs.scenarios import (
    known_scenario,
    known_stage,
    scenario_of,
    split_scenario,
    stem_of,
    text_hash,
)


def objectives_of(tags: dict | None) -> list[str]:
    """The catalog keys of a `question_objectives` record, main one first; [] when the
    question is not tagged. A key that left the catalog is dropped."""
    raw = (tags or {}).get("objectives")
    return [k for k in raw if known_objective(k)] if isinstance(raw, list) else []


def difficulty_of(tags: dict | None) -> int:
    """1..3 from a `question_objectives` record; 0 when the question is not tagged."""
    value = (tags or {}).get("difficulty")
    return value if not isinstance(value, bool) and value in (1, 2, 3) else 0


def misconceptions_of(tags: dict | None, count: int, correct: int | Iterable[int]) -> list[str]:
    """One text per answer: what picking it suggests the player got wrong ("" for a
    correct answer and wherever the record has none). This is part of the answer key.
    `correct` is the correct index or a collection of them."""
    correct = {correct} if isinstance(correct, int) else set(correct)
    raw = (tags or {}).get("distractors")
    raw = raw if isinstance(raw, list) else []
    texts = []
    for i in range(count):
        item = raw[i] if i < len(raw) else None
        text = item.get("misconception") if isinstance(item, dict) else None
        texts.append(text if isinstance(text, str) and i not in correct else "")
    return texts


def usable_story(original: dict, record: dict | None) -> dict | None:
    """`record` (a `question_story` record) if it was written for this text of the
    question and names a known stage, else None: a question edited since has no story."""
    if not isinstance(record, dict) or known_stage(record.get("stage")) is None:
        return None
    return record if record.get("text_hash") == text_hash(original) else None


def chapter_of(original: dict, record: dict | None) -> str:
    """The key of the question's chapter, "" when it has none. A scenario paragraph
    decides it; a question without a paragraph belongs to the chapter its (usable)
    story record names, which the model picked. A paragraph no chapter claims gives
    none, whatever a record says. A kind with chapters placed by domain (`kinds.py`:
    developer questions) takes the chapter its usable story record names, which the
    frame step stored from the question's hub and domain; another kind without chapters
    has none."""
    if not has_chapters(original):
        if not has_domain_chapters(original):
            return ""
        return known_scenario((usable_story(original, record) or {}).get("scenario")) or ""
    scenario = scenario_of(original)
    if scenario is not None:
        return scenario.key
    if split_scenario((original.get("prompt") or {}).get("question"))[0]:
        return ""
    return known_scenario((usable_story(original, record) or {}).get("scenario")) or ""


def _placed(original: dict, chapter: str) -> bool:
    """Whether the question has its place in the story: a chapter, or, for a kind
    without chapters (a developer question), its stage alone."""
    return bool(chapter) or not has_chapters(original)


def story_of(original: dict, record: dict | None) -> dict:
    """What a question shows of the story before it is answered. For a question with a
    scenario paragraph the chapter and the stem come from its text, so they are there
    without a story record; the stage and the beat need one."""
    chapter = chapter_of(original, record)
    record = usable_story(original, record) if _placed(original, chapter) else None
    return {
        "scenario": chapter,
        "stem": stem_of(original),
        "stage": record["stage"] if record else "",
        "beat": (record.get("beat") or "") if record else "",
    }


def has_flow(record: dict | None) -> bool:
    """Whether the record holds a flow. Writing a decomposition clears its flow, so a
    stored flow is always one of the stored decomposition."""
    return bool(record) and record.get("flow") is not None


def matches(record: dict | None, doc: dict) -> bool:
    """Whether a stored record was written for the question's text as it is (an edited
    question has none until that step runs again)."""
    return record is not None and record.get("text_hash") == text_hash(doc)


# Seed records are ordered by hand from 1. Records written by the model come after them,
# easier questions first: `ICA_ORDER` plus the question's difficulty (0 when untagged).
ICA_ORDER = 1000
