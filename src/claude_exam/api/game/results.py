"""The result of an answer: what a round may tell once a question is answered, and what a
multi-select pick may tell before it is scored."""

from claude_exam.api.game.cards import told_by_guide
from claude_exam.api.game.round_rules import (
    correct_set,
    picks_of,
)
from claude_exam.api.game.schemas import (
    GameCardAnswerResult,
    GameCardKey,
    GameDoor,
    GameOutcome,
    GameReview,
)


def open_doors(entry: dict, picks: list[int]) -> list[GameDoor]:
    """Where a scored question of a campaign leads: the doors of its round entry but the
    REPAIRS ones about a wrong answer the player did not give. A question is offered once:
    the line about the mistake just made takes the place of any other to the same one."""
    found: dict[str, GameDoor] = {}
    for d in entry.get("doors") or []:
        mistake = d.get("answer") is not None
        if mistake and d["answer"] not in picks:
            continue
        if mistake or d["target"] not in found:
            found[d["target"]] = GameDoor(question_id=d["target"], type=d["type"], line=d["line"])
    return list(found.values())


def held_back(outcome: GameOutcome) -> GameOutcome:
    """An outcome as a multi-select pick shows it before the question is scored: only
    what names no other card (the rest may give another correct one away)."""
    return GameOutcome(
        index=outcome.index,
        verdict=outcome.verdict,
        impact=outcome.impact,
        beats=list(outcome.beats),
        finding=outcome.finding,
        next_move=outcome.next_move,
    )


def card_answer_result(
    question_id: str, answer_index: int, entry: dict, round_doc: dict
) -> GameCardAnswerResult:
    """The result of `answer_index` as the round stands. On a multi-select question it
    is partial (key held back) until the question is scored and the whole key from then
    on, also for a repeated earlier pick: a retry never takes a scored question back."""
    key = GameCardKey.model_validate(entry["key"])
    correct = correct_set(entry)
    needed = len(correct)
    picks = picks_of(round_doc, question_id) if needed > 1 else []
    if needed == 1:
        picks = [answer_index]
    elif answer_index not in picks:
        picks = [*picks, answer_index]
    scored = len(picks) >= needed
    found = [i for i in picks if i in correct]
    common = {
        "question_id": question_id,
        "answer_index": answer_index,
        "picked": picks,
        "found": found,
        "needed": needed,
        "scored": scored,
        "solved": set(correct) <= set(picks),
        "fifty_fifty_remaining": round_doc.get("fifty_fifty_remaining", 0),
        "correct_streak": round_doc.get("correct_streak", 0),
        "reveal_remaining": round_doc.get("reveal_remaining", 0),
        "skill_earned": question_id in (round_doc.get("secrets_earned") or []),
    }
    if not scored:
        return GameCardAnswerResult(
            **common,
            is_correct=answer_index in correct,
            correct_index=-1,
            outcome=held_back(key.outcomes[answer_index]),
            outcomes=[held_back(key.outcomes[i]) for i in picks],
            review=GameReview(),
        )
    is_correct = set(picks[:needed]) == set(correct)
    return GameCardAnswerResult(
        **common,
        is_correct=is_correct,
        correct_index=key.correct,
        correct_indices=correct,
        outcome=key.outcomes[answer_index],
        outcomes=key.outcomes,
        story_line=key.win if is_correct else key.fail,
        review=key.review,
        rule=key.rule,
        answer_requirements=key.answer_requirements,
        resolution_flow=key.resolution_flow,
        # Its setup was not in the briefing of such a round (`cards.guided`).
        analogy="" if told_by_guide(round_doc.get("filters"), key) else key.analogy,
        explainer=key.explainer,
        patterns=list(key.patterns),
        doors=open_doors(entry, picks[:needed]),
    )
