"""What a prompt is written from: the question as text blocks, and the decomposition without
what only its answers name."""

from claude_exam.api.content.leaks import answer_only_entities, names_entity
from claude_exam.api.content.question_view import KeyFreeQuestion, as_view, key_free
from claude_exam.api.content.schemas import QuestionDecomposition
from claude_exam.api.questions.domain import correct_indices, letter
from claude_exam.api.questions.normalization import clean_plain


def question_block(q: KeyFreeQuestion) -> str:
    """The scenario and the question, as the flow's model reads them: no answers, no key."""
    parts = []
    if q.paragraph:
        parts.append(f"SCENARIO (background):\n{q.paragraph}")
    parts.append(f"QUESTION:\n{q.stem}")
    return "\n\n".join(parts)


def key_block(doc: dict) -> str:
    """The question with its answers, key, feedback and explanation: for the steps that see
    the key."""
    _paragraph, _stem, answers = source_parts(doc)
    correct = set(correct_indices(doc))
    feedbacks = [clean_plain(f) for f in (doc.get("prompt") or {}).get("feedbacks", [])]
    lines = "\n".join(
        f"  {letter(i)}. {a}{'  [CORRECT]' if i in correct else ''}"
        + (f"\n     feedback: {feedbacks[i]}" if i < len(feedbacks) else "")
        for i, a in enumerate(answers)
    )
    explanation = clean_plain((doc.get("prompt") or {}).get("explanation", ""))
    return "\n\n".join(
        [question_block(key_free(doc)), f"ANSWERS:\n{lines}", f"OFFICIAL EXPLANATION:\n{explanation}"]
    )


def source_text(doc: dict) -> str:
    paragraph, stem, answers = source_parts(doc)
    return "\n".join([paragraph, stem, *answers])


def source_parts(question: KeyFreeQuestion | dict) -> tuple[str, str, list[str]]:
    """The scenario paragraph, the question itself and the answers, cleaned (from the
    key-free view, so a record passed here is reduced to one first)."""
    q = as_view(question)
    return q.paragraph, q.stem, list(q.answers)


def scenario_view(decomposition: QuestionDecomposition, doc: KeyFreeQuestion | dict) -> QuestionDecomposition:
    """The decomposition as the pre-answer flow may use it: without the answer options,
    the entities only they name (and the references to those), and the open questions
    and success criteria that name such an entity."""
    only = answer_only_entities(decomposition, doc)
    gone = {e.id for e in only}
    view = decomposition.model_copy(deep=True)
    view.answer_options = []
    view.entities = [e for e in view.entities if e.id not in gone]
    for event in view.events:
        event.actor_id = None if event.actor_id in gone else event.actor_id
        event.target_id = None if event.target_id in gone else event.target_id
        event.input_ids = [i for i in event.input_ids if i not in gone]
        event.output_ids = [i for i in event.output_ids if i not in gone]
    view.relationships = [
        r for r in view.relationships if r.source_id not in gone and r.target_id not in gone
    ]
    view.problem.affected_entities = [i for i in view.problem.affected_entities if i not in gone]
    view.ambiguities_and_unknowns = [a for a in view.ambiguities_and_unknowns if not names_entity(a, only)]
    view.question_intent.success_criteria = [
        s for s in view.question_intent.success_criteria if not names_entity(s, only)
    ]
    return view


def listed_actions(decomposition: QuestionDecomposition, q: KeyFreeQuestion | dict) -> list:
    """The actions a question is drawn with: the events of the scenario as the pre-answer
    flow may use them (`scenario_view`: no reference to an entity only an answer names)
    that happened (with a `sequence`; one without is what should happen, left out), in
    order."""
    events = [e for e in scenario_view(decomposition, q).events if e.sequence is not None]
    return sorted(events, key=lambda e: e.sequence)


def explained_text(doc: dict) -> str:
    """The question with its feedback and explanation: what a number or a term of a text
    written after answering may come from."""
    prompt = doc.get("prompt") or {}
    extra = [prompt.get("explanation") or "", *(f or "" for f in prompt.get("feedbacks") or [])]
    return "\n".join([source_text(doc), *extra])
