"""Kinds of exam question: the discriminator stored on every `examination` document.

The bank holds questions of more than one exam, and they are not shaped alike:

- `architect` (Claude Certified Architect practice exams): `SCENARIO: <paragraph>
  QUESTION: <stem>`, where the paragraph is one of a few repeated word for word, so it
  names the question's chapter of the game's story (`scenario_catalog.scenario_of`).
- `developer` (Claude Certified Developer practice exams): a bare stem with its own
  situation and no shared paragraph. Such a question belongs to no chapter: the story
  step gives it a stage only, and the whole question is its stem.

`questions/mappers.py` sets `kind` when a file is imported (the kind the uploader gives,
else the one the file name names; never guessed from the shape, since a developer file
may carry `SCENARIO:` paragraphs too) and
brings each source format to the one stored structure; `schemas/questions.py` has the
discriminated union over it. Code that has to treat the kinds differently asks the
rules here (`rules_of(doc)`), and passes the document on as a dict as before. A document
stored before `kind` existed is an architect question.

This module imports nothing of the app, so the catalogs and the pipeline can use it.
"""

from typing import Any, Literal, NamedTuple

ARCHITECT = "architect"
DEVELOPER = "developer"
QuestionKind = Literal["architect", "developer"]
KINDS: tuple[str, ...] = (ARCHITECT, DEVELOPER)
# Every document stored before the field existed is one of these.
DEFAULT_KIND = ARCHITECT


class KindRules(NamedTuple):
    # True: the chapter is read from the question's scenario paragraph, and a question
    # without one gets a chapter picked by the model. False: no chapter at all; the
    # story places the question by stage only, and its stem is the whole question.
    chapters: bool


RULES: dict[str, KindRules] = {
    ARCHITECT: KindRules(chapters=True),
    DEVELOPER: KindRules(chapters=False),
}


def kind_of(value: Any) -> str:
    """The kind of a stored document, an import item or a model (the discriminator of
    `schemas.questions.ExamQuestion`); a missing or empty field is `DEFAULT_KIND`. An
    unknown value is returned as it is, so validation can refuse it."""
    kind = value.get("kind") if isinstance(value, dict) else getattr(value, "kind", None)
    return kind or DEFAULT_KIND


def rules_of(doc: Any) -> KindRules:
    """The rules of `doc`'s kind (an unknown kind gets the default's)."""
    return RULES.get(kind_of(doc), RULES[DEFAULT_KIND])


def has_chapters(doc: Any) -> bool:
    return rules_of(doc).chapters
