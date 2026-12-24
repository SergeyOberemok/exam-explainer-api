"""The text search of the question bank: what `$text` is asked and how a hit is shown.
The query runs in `QuestionRepository.ranked`; the study search is
`QuestionService.search`, the game's `CardService.search`."""

import re

from claude_exam.api.core.text import squash
from claude_exam.api.questions.domain import answers_of, correct_indices
from claude_exam.api.questions.schemas import SearchHit

# Ranking is done by MongoDB: a weighted text index (`TEXT_INDEX_*`, created in the
# app lifespan) scored with `$meta: "textScore"`.
TEXT_INDEX_NAME = "examination_text"
TEXT_INDEX_KEYS = [
    ("prompt.question", "text"),
    ("prompt.explanation", "text"),
    ("prompt.answers", "text"),
    ("section", "text"),
]
TEXT_INDEX_WEIGHTS = {
    "prompt.question": 10,
    "section": 3,
    "prompt.explanation": 2,
    "prompt.answers": 1,
}

# In `$search`, `"..."` is a phrase every match must contain and a word starting with `-`
# is excluded. Pasted text is plain words: a pasted `--max-turns` would otherwise hide
# the very question that mentions it, and one quoted phrase would hide almost all.
_OPERATORS = re.compile(r'["\\“”„]|(?<!\S)[-‐-―−]+')


def plain_terms(text: str) -> str:
    """The words of `text` with the `$text` operators (phrases, negation) removed."""
    return squash(_OPERATORS.sub(" ", text))


def build_filter(query: str, section: str = "", assessment_type: str = "") -> dict:
    """`$text` match plus optional exact filters. Empty strings mean "any"."""
    flt: dict = {"$text": {"$search": plain_terms(query)}}
    if section:
        flt["section"] = section
    if assessment_type:
        flt["assessment_type"] = assessment_type
    return flt


def to_hit(doc: dict) -> SearchHit:
    answers = [str(a) for a in answers_of(doc)]
    prompt = doc.get("prompt") or {}
    return SearchHit(
        id=str(doc["_id"]),
        score=float(doc.get("score") or 0.0),
        section=doc.get("section") or "",
        assessment_type=doc.get("assessment_type") or "",
        question=prompt.get("question") or "",
        answers=answers,
        correct_answers=[answers[i] for i in correct_indices(doc)],
        explanation=prompt.get("explanation") or "",
    )
