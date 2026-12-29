"""The two texts a player reads before answering, from the stored records."""

from typing import NamedTuple

from claude_exam.api.content.records import matches


class Shown(NamedTuple):
    problem: str
    fact: str


def shown_texts(doc: dict, case: dict | None, explainer: dict | None) -> Shown | None:
    """As the guide shows them (`steps/compose.py` `_explainer`): an explainer from before it
    had a `problem` shows the case's cause. None without a current explainer and case."""
    if not matches(explainer, doc) or "fact" not in explainer or not matches(case, doc):
        return None
    shown = Shown(explainer.get("problem") or case.get("cause") or "", explainer.get("fact") or "")
    return shown if all(t.strip() for t in shown) else None
