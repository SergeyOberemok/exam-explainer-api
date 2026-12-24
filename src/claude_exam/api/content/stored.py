"""The results of the steps on a `question_decomposition` record, read safely: each reader
answers with nothing (None, {} or "") when the step has not run or the stored form is
malformed."""

from pydantic import ValidationError

from claude_exam.api.content.records import matches
from claude_exam.api.content.schemas import (
    Analogy,
    AnalogyPayoff,
    Background,
    BackgroundCheck,
    OptionFlow,
    OptionFlows,
    PromptEntities,
    QuestionDecomposition,
)
from claude_exam.api.content.version_facts import version_fault


def read_background(record: dict | None, checked: bool = True) -> Background | None:
    """The stored background of a decomposition record (`background.py`; None without
    one, or a malformed one). With `checked` (what the briefing and the analogy read),
    the facts its stored check dropped are left out (`background_check.py`); without a
    check of these facts (none, a malformed one, or one made of other facts) the facts
    the check's code rule drops are left out (`version_facts.version_fault`)."""
    stored = (record or {}).get("background")
    if not stored:
        return None
    try:
        background = Background.model_validate(stored)
    except ValueError:
        return None
    if not checked:
        return background
    unchecked = Background(facts=[f for f in background.facts if not version_fault(f.text)])
    try:
        check = BackgroundCheck.model_validate((record or {}).get("background_check") or {"verdicts": []})
    except ValueError:
        return unchecked
    if [v.text for v in check.verdicts] != [f.text for f in background.facts]:
        return unchecked
    return Background(facts=[f for f, v in zip(background.facts, check.verdicts) if v.keep])


def read_analogy(record: dict | None) -> Analogy | None:
    """The stored analogy of a decomposition record (`analogy.py`; None without one, a
    malformed one, or an empty setup: there is nothing to show)."""
    stored = (record or {}).get("analogy")
    if not stored:
        return None
    try:
        analogy = Analogy.model_validate(stored)
    except ValueError:
        return None
    return analogy if analogy.setup.strip() else None


def read_payoff(record: dict | None) -> str:
    """The stored payoff text of a decomposition record ("" without one)."""
    stored = (record or {}).get("analogy_payoff")
    try:
        return AnalogyPayoff.model_validate(stored).text.strip() if stored else ""
    except ValueError:
        return ""


def read_decomposition(record: dict | None, doc: dict) -> QuestionDecomposition | None:
    """The stored decomposition of a question when it is current, else None (a
    malformed one reads as None too)."""
    if not matches(record, doc):
        return None
    try:
        return QuestionDecomposition.model_validate(record.get("semantic"))
    except ValidationError:
        return None


def read_option_flows(record: dict | None, count: int) -> dict[int, OptionFlow]:
    """The stored answer steps by answer index, {} without ones that fit `count`
    answers."""
    try:
        flows = OptionFlows.model_validate((record or {})["option_flows"])
    except (ValueError, KeyError, TypeError):
        return {}
    options = {o.index: o for o in flows.options}
    return options if sorted(options) == list(range(count)) else {}


def stored_entities(record: dict | None) -> PromptEntities:
    """The entities of a `question_decomposition` record (none when malformed)."""
    try:
        return PromptEntities.model_validate((record or {}).get("entities") or {})
    except ValueError:
        return PromptEntities()
