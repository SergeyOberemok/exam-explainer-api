"""A question's stored records as the parts of its game document (`pipeline/steps/compose.py`
puts them together)."""

from pydantic import ValidationError

from claude_exam.api.catalogs.icons import known as known_icon
from claude_exam.api.content.records import has_flow, matches
from claude_exam.api.content.schemas import DecisionFlow
from claude_exam.api.game.domain import logger
from claude_exam.api.game.schemas import GameFlow, GamePart, GameReview
from claude_exam.api.questions.domain import answers_of


def game_flow(flow: dict | None) -> GameFlow:
    """A stored `DecisionFlow` as the game reads it; empty when there is none or it is
    malformed (a flow is decoration, like the entities)."""
    if not flow:
        return GameFlow()
    try:
        parsed = DecisionFlow.model_validate(flow)
    except ValidationError as e:
        logger.warning("ignoring malformed flow: %s", e)
        return GameFlow()
    return GameFlow(
        primary=parsed.visualization.primary,
        secondary=list(parsed.visualization.secondary),
        reason=parsed.visualization.reason,
        trigger=parsed.trigger,
        # A stored key can outlive its catalog entry: serve it as "no icon".
        nodes=[n.model_copy(update={"icon": known_icon(n.icon) or ""}) for n in parsed.nodes],
        edges=parsed.edges,
    )


def _current_decomposition(original: dict, record: dict | None) -> dict | None:
    """The question's `question_decomposition` record when it was written for the
    question's text as it is (an edited question has none)."""
    return record if matches(record, original) else None


def flow_of(original: dict, record: dict | None) -> GameFlow:
    """The pre-answer flow of a question from its `question_decomposition` record. The
    flow, the parts and the entities are all on that record and a new decomposition
    clears the flow, so they always name the same ids."""
    current = _current_decomposition(original, record)
    if not has_flow(current):
        return GameFlow()
    return game_flow(current["flow"])


def parts_of(record: dict | None) -> list[GamePart]:
    """The semantic parts of a `question_decomposition` record ([] when it has none or
    they are malformed)."""
    raw = (record or {}).get("parts")
    if not isinstance(raw, list):
        return []
    try:
        return [GamePart.model_validate(p) for p in raw]
    except ValidationError:
        return []


def to_review(doc: dict) -> GameReview:
    """Explanation and one feedback per answer (empty where the source has none)."""
    prompt = doc.get("prompt") or {}
    feedbacks = prompt.get("feedbacks") or []
    return GameReview(
        explanation=prompt.get("explanation") or "",
        feedbacks=[(feedbacks[i] or "") if i < len(feedbacks) else "" for i in range(len(answers_of(doc)))],
    )
