"""Does a text shown before answering give an answer away? One definition for every step.

A text a player reads before answering (a decomposition's scenario facts, a semantic
part, a flow label, the story beat) leaks when it

- names an entity only an answer option names (`AnswerOnly.entities`: what the answers
  propose, such as "a separate review instance"; one the scenario paragraph or the stem
  names is part of the situation and may be shown), or
- contains the text of an answer (at least `MIN_ANSWER_CHARS` long, and not already in
  the scenario or stem, which the player reads anyway).

`answer_only` computes those terms once per question, from the key-free view and, when
there is one, its decomposition; `leak` tests one text and `leak_errors` turns the
findings into gate messages for `llm.ask.ask_validated`. Nothing here reads the answer
key: `points_at_correct`, the soft check for reports, gets the correct index passed in.
"""

import re
from dataclasses import dataclass

from claude_exam.api.content.question_view import KeyFreeQuestion, as_view
from claude_exam.api.content.schemas import QuestionDecomposition
from claude_exam.api.core.text import normalize
from claude_exam.api.questions.domain import letter

# An answer shorter than this is a word or two ("Opus", "Use hooks"): finding it in a
# text says nothing.
MIN_ANSWER_CHARS = 20
# Names and aliases under this length match inside other words.
MIN_TERM_CHARS = 4


def names_in(entity, text: str) -> bool:
    """Whether `text` (normalized) names this entity, by its evidence, its name or one
    of its aliases."""
    terms = [entity.evidence, entity.name, *entity.aliases]
    return any(len(normalize(t)) >= 3 and normalize(t) in text for t in terms)


def _starts_a_word(term: str, text: str) -> bool:
    return any(
        not (term[0].isalnum() and m.start() and text[m.start() - 1].isalnum())
        for m in re.finditer(re.escape(term), text)
    )


def names_entity(text: str, entities) -> str:
    """The first name or alias of `entities` that `text` contains ("" when none); terms
    under `MIN_TERM_CHARS` characters are ignored. A term counts from the start of a word
    ("stop partway" does not name "Top P"), whatever its ending ("hooks" names "hook")."""
    normalized = normalize(text)
    for entity in entities:
        for term in (entity.name, *entity.aliases):
            wanted = normalize(term)
            if len(wanted) >= MIN_TERM_CHARS and _starts_a_word(wanted, normalized):
                return term
    return ""


def _scenario(question: KeyFreeQuestion) -> str:
    return normalize("\n".join([question.paragraph, question.stem]))


def answer_only_entities(decomposition: QuestionDecomposition, question: "KeyFreeQuestion | dict") -> list:
    """The entities the scenario paragraph and the stem do not name: what the answers
    propose (a separate instance, a personal skills folder), or the model's own words."""
    scenario = _scenario(as_view(question))
    return [e for e in decomposition.entities if not names_in(e, scenario)]


@dataclass(frozen=True)
class AnswerOnly:
    """What a pre-answer text of one question must not contain."""

    # Entities no scenario text names (`answer_only_entities`).
    entities: tuple = ()
    # Normalized answer texts long enough to test, by answer index; "" for one that is
    # too short or that the scenario already contains.
    answers: tuple[str, ...] = ()
    # The `entities` an answer actually names (one no text names at all is the model's
    # own word, not an answer's).
    proposed: tuple = ()

    def narrow(self) -> "AnswerOnly":
        """Only what an answer names. For a text written from the raw question (the
        decomposition, its parts, the beat), which may well reuse the
        model's own word for something; the flow, drawn from `scenario_view` where such
        entities are already gone, keeps the wide set."""
        return AnswerOnly(entities=self.proposed, answers=self.answers, proposed=self.proposed)


def answer_only(
    question: "KeyFreeQuestion | dict", decomposition: QuestionDecomposition | None = None
) -> AnswerOnly:
    """The leak terms of a question (entities only with a decomposition)."""
    q = as_view(question)
    scenario = _scenario(q)
    answers = tuple(
        a if len(a) >= MIN_ANSWER_CHARS and a not in scenario else ""
        for a in (normalize(a) for a in q.answers)
    )
    if decomposition is None:
        return AnswerOnly(answers=answers)
    entities = tuple(answer_only_entities(decomposition, q))
    answer_text = normalize(" ".join(q.answers))
    proposed = tuple(e for e in entities if names_in(e, answer_text))
    return AnswerOnly(entities=entities, answers=answers, proposed=proposed)


def terms_key(terms: AnswerOnly) -> str:
    """What of `terms` an input key must cover: the names and aliases of its entities,
    sorted ("" without any). The answers come from the question, whose text is in the
    messages already; the entities come from the decomposition, which a gate reads but
    the messages of the beat do not show."""
    names = {normalize(t) for e in terms.entities for t in (e.name, *e.aliases)}
    return "|".join(sorted(n for n in names if n))


def leak(text: str, terms: AnswerOnly) -> str:
    """Why `text` gives an answer away ("" when it does not)."""
    named = names_entity(text, terms.entities)
    if named:
        return f"names {named!r}, which only an answer option mentions"
    normalized = normalize(text)
    for i, answer in enumerate(terms.answers):
        if answer and answer in normalized:
            return f"repeats answer {letter(i)}"
    return ""


def leak_errors(texts, terms: AnswerOnly, why: str) -> list[str]:
    """Gate messages, one per leaking `(where, text)`: "<where> <reason>: <why>"."""
    errors = []
    for where, text in texts:
        reason = leak(text, terms)
        if reason:
            errors.append(f"{where} {reason}: {why}")
    return errors


_WORD = re.compile(r"[a-z][a-z0-9_-]{3,}")
# Words long enough for `_WORD` that say nothing about what an answer proposes.
_FILLER = frozenset(
    {
        "with",
        "from",
        "only",
        "that",
        "this",
        "than",
        "then",
        "into",
        "onto",
        "each",
        "when",
        "what",
        "which",
        "they",
        "them",
        "their",
        "there",
        "have",
        "will",
        "been",
        "before",
        "after",
        "also",
        "more",
        "most",
        "some",
        "such",
        "does",
        "every",
    }
)


def _root(word: str) -> str:
    """A word without a plural or third-person "s", so "delegates" and "delegate" match."""
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _words(text: str) -> set[str]:
    return {_root(w) for w in _WORD.findall(text.lower()) if w not in _FILLER}


# A word shaped like an identifier in the original text: snake_case, a digit, a dot
# inside, or camelCase ("allowed_domains", "max_tokens", "PreToolUse", "claude-haiku-4").
_IDENTIFIER = re.compile(r"\b[A-Za-z][\w.-]*(?:[_\d]|\.[A-Za-z]|[a-z][A-Z])[\w.-]*\b")


def answer_words(
    text: str,
    question: "KeyFreeQuestion | dict",
    decomposition: QuestionDecomposition | None = None,
) -> list[str]:
    """The words of `text` that name what an answer proposes, sorted: words an answer
    uses and the scenario paragraph and the stem do not (filler left out, a plural
    counted as its singular), and of those only the distinctive ones: an identifier an
    answer writes (`_IDENTIFIER`: "allowed_domains", "PreToolUse"), or the one-word name
    or alias of an entity only an answer names (`answer_only_entities`: "Backoff",
    "Webhook"). A longer name is refused whole by `leak`; its single words ("context"
    of "Context Editing") are not counted, nor plain words that happen to occur only in
    the answers ("message", "read", "session"): no rewording avoids them. A text
    written from what the model knows (`background.py`) may use none."""
    q = as_view(question)
    given = _words(q.paragraph) | _words(q.stem)
    distinctive = {w for a in q.answers for m in _IDENTIFIER.finditer(a) for w in _words(m.group(0))}
    if decomposition is not None:
        for entity in answer_only_entities(decomposition, q):
            for name in (entity.name, *entity.aliases):
                if len(name.split()) == 1:
                    distinctive |= _words(name)
    answers = set().union(*(_words(a) for a in q.answers)) if q.answers else set()
    return sorted((_words(text) & distinctive & answers) - given)


def points_at_correct(
    texts, question: "KeyFreeQuestion | dict", correct: list[int], what: str = "the text"
) -> str:
    """A soft check (never rejects): when `texts` share clearly more words with a
    correct answer than with any answer outside `correct`, they may point at it. Words
    of the scenario paragraph and the stem do not count (the player reads them anyway,
    and the pre-answer texts are drawn from them), nor filler words; a plural matches
    its singular. "" when nothing stands out. With several correct answers (a
    multi-select question) each is tested against the others. The caller passes
    `correct`, so this module never reads the key."""
    q = as_view(question)
    words = _words(" ".join(texts))
    given = _words(q.paragraph) | _words(q.stem)
    overlap = [len((_words(a) - given) & words) for a in q.answers]
    correct = [i for i in correct if 0 <= i < len(overlap)]
    rest = [o for i, o in enumerate(overlap) if i not in correct]
    if not correct or not rest:
        return ""
    others = max(rest)
    for c in correct:
        best = overlap[c]
        if best >= 2 and best >= 2 * max(others, 1):
            which = "the correct answer" if len(correct) == 1 else "a correct answer"
            return f"{what} shares {best} words with {which} {letter(c)} and at most {others} with the others"
    return ""
