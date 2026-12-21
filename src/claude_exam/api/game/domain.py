"""Pure game rules and mappings: no database, no HTTP.

Questions come from `examination` (id in `_id`); the pipeline's records name them by
`question_id`, the examination id as a *string*, so the code always joins through
`str(_id)`.
"""

import logging
import random
from collections.abc import Iterable

from pydantic import ValidationError

from claude_exam.api.icon_catalog import known as known_icon
from claude_exam.api.ids import object_id_or_none
from claude_exam.api.kinds import has_chapters, has_domain_chapters
from claude_exam.api.objective_catalog import known as known_objective
from claude_exam.api.pipeline import decompose, hold
from claude_exam.api.scenario_catalog import (
    known_scenario,
    known_stage,
    scenario_of,
    split_scenario,
    stem_of,
    text_hash,
)
from claude_exam.api.schemas.decomposition import (
    DecisionFlow,
)
from claude_exam.api.schemas.game import GameFlow, GamePart, GameReview
from claude_exam.api.text import phrase_pattern

logger = logging.getLogger(__name__)

# A round is dropped this long after it was last played or resumed (TTL on `touched_at`).
ROUND_TTL_SECONDS = 30 * 24 * 60 * 60
# A round starts with this many 50/50 charges and never holds more.
FIFTY_FIFTY_CHARGES = 3
# This many correct answers in a row give one spent charge back.
STREAK_FOR_CHARGE = 3
FIFTY_FIFTY_ELIMINATES = 2
# The pipeline takes a question with up to this many answers (as `QuestionCreate`): it
# decomposes, resolves, plays out and composes each answer, whatever their number.
MAX_STORED_ANSWERS = 10
# The game has one card and one key per answer. A client says how many cards it can lay
# out (`max_answers` on a round, the search and the counts, 2..GAME_MAX_ANSWERS_LIMIT);
# one that doesn't gets this many, and a composed question with more is stored but not
# served to it (`card_repository.served_query`).
GAME_MAX_ANSWERS = 4
GAME_MAX_ANSWERS_LIMIT = 6
# Upper bound on questions in one round (start, batches and search adds together). Keeps
# a round document far below MongoDB's 16 MB limit (an entry is a few KB at most).
MAX_ROUND_QUESTIONS = 500
# `$sample` runs on the pre-filter and `is_playable` has the last word, so ask for more
# than needed and trim: a round then rarely comes back short.
OVERSAMPLE_FACTOR = 2
# A multi-select question ("Select TWO") is played as a discovery: one card per pick,
# the first `picks_needed` picks scored all or nothing.
MULTI_SELECT = "multi-select"
# The `assessment_type` a client sends to be served every kind of question (single and
# multi-select mixed); empty leaves multi-select out, any other value is an exact match.
ASSESSMENT_ANY = "any"
MIN_WRONG_FOR_MULTI = 2
# Secret crates: a board gets one per SECRETS_PER_CRATES crates (at least one, at
# most MAX_SECRETS), among its hardest questions. A correct scored answer on one,
# without a Reveal on it, earns one Reveal charge; a Reveal shows one correct answer.
SECRETS_PER_CRATES = 12
MAX_SECRETS = 4


def secret_count(board_size: int) -> int:
    """How many secret crates a board of `board_size` crates gets (0 for none)."""
    if board_size <= 0:
        return 0
    return max(1, min(MAX_SECRETS, board_size // SECRETS_PER_CRATES))


def _stored_difficulty(doc: dict) -> int:
    value = doc.get("difficulty")
    return value if not isinstance(value, bool) and value in (1, 2, 3) else 0


def pick_secrets(docs: list[dict], board_size: int = 0) -> list[str]:
    """The question ids of a new board's secret crates: `secret_count` of them (the
    board's size, else the number of `docs`), drawn at random among the hardest of
    `docs` (every question as hard as the last one needed counts as one of them)."""
    wanted = min(len(docs), secret_count(board_size or len(docs)))
    if wanted == 0:
        return []
    ranked = sorted(docs, key=_stored_difficulty, reverse=True)
    cutoff = _stored_difficulty(ranked[wanted - 1])
    pool = [d["question_id"] for d in ranked if _stored_difficulty(d) >= cutoff]
    return random.sample(pool, wanted)


def spread_secrets(ordered: list[dict], board_size: int = 0) -> list[str]:
    """The secret crates of a board played in walk order (`ordered`, the walk's first
    questions): the board's `board_size` crates (else every one of `ordered`) cut into
    `secret_count` equal stretches, and one of the hardest of each stretch, at random
    among ties, so the secrets come along the whole walk instead of its start."""
    board = ordered[: board_size or len(ordered)]
    wanted = min(len(board), secret_count(len(board)))
    picked = []
    for n in range(wanted):
        stretch = board[n * len(board) // wanted : (n + 1) * len(board) // wanted]
        hardest = max(_stored_difficulty(d) for d in stretch)
        picked.append(random.choice([d["question_id"] for d in stretch if _stored_difficulty(d) == hardest]))
    return picked


def letter_to_index(letter: object) -> int:
    """'a' -> 0, 'b' -> 1, ...; -1 for anything that isn't a single letter
    (correct_response stores option letters, but stored data may be malformed)."""
    s = letter.strip().lower() if isinstance(letter, str) else ""
    return ord(s) - ord("a") if len(s) == 1 else -1


def answers_of(doc: dict) -> list:
    return (doc.get("prompt") or {}).get("answers") or []


def correct_indices(doc: dict) -> list[int]:
    count = len(answers_of(doc))
    return sorted(
        {
            i
            for i in map(letter_to_index, doc.get("correct_response") or [])
            if 0 <= i < count
        }
    )


def is_multi_select(doc: dict) -> bool:
    return (doc.get("assessment_type") or "") == MULTI_SELECT


def picks_needed(doc: dict) -> int:
    """How many cards a player picks to answer: the number of correct answers."""
    return len(correct_indices(doc))


def has_valid_key(doc: dict) -> bool:
    """2..MAX_STORED_ANSWERS answers and either exactly one correct answer, or a
    multi-select question with several correct ones and at least `MIN_WRONG_FOR_MULTI`
    wrong ones (so the discovery and the 50/50 still mean something). What the pipeline
    needs to resolve, play out and compose a question; the game serves fewer answers
    (`fits_game`)."""
    count = len(answers_of(doc))
    correct = len(correct_indices(doc))
    if not 2 <= count <= MAX_STORED_ANSWERS:
        return False
    if correct == 1:
        return True
    return is_multi_select(doc) and correct >= 2 and count - correct >= MIN_WRONG_FOR_MULTI


def game_max_answers(max_answers: object = None) -> int:
    """The answer limit a client asked for, kept within 2..GAME_MAX_ANSWERS_LIMIT
    (`GAME_MAX_ANSWERS` when it asked for none)."""
    if not isinstance(max_answers, int) or isinstance(max_answers, bool):
        return GAME_MAX_ANSWERS
    return max(2, min(max_answers, GAME_MAX_ANSWERS_LIMIT))


def fits_game(doc: dict, max_answers: int = GAME_MAX_ANSWERS_LIMIT) -> bool:
    """At most `max_answers` answers (by default the most any client lays out): the game
    has a card for each."""
    return len(answers_of(doc)) <= game_max_answers(max_answers)


def has_playable_key(doc: dict) -> bool:
    """`has_valid_key`, with no more answers than a game client can take (`fits_game`)."""
    return has_valid_key(doc) and fits_game(doc)


def is_playable(doc: dict) -> bool:
    """`has_playable_key`, and not held for manual processing (`hold.is_held`)."""
    return has_playable_key(doc) and not hold.is_held(doc)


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
    story step stored from the question's hub and domain; another kind without chapters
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


def outcomes_of(original: dict, record: dict | None) -> dict:
    """The story line for a correct and for a wrong answer ("" without a record). Part
    of what a round keeps back until the question is answered."""
    record = usable_story(original, record) if _placed(original, chapter_of(original, record)) else None
    return {
        "win": (record.get("win") or "") if record else "",
        "fail": (record.get("fail") or "") if record else "",
    }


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
    return record if decompose.matches(record, original) else None


def flow_of(original: dict, record: dict | None) -> GameFlow:
    """The pre-answer flow of a question from its `question_decomposition` record. The
    flow, the parts and the entities are all on that record and a new decomposition
    clears the flow, so they always name the same ids."""
    current = _current_decomposition(original, record)
    if not decompose.has_flow(current):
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
        feedbacks=[
            (feedbacks[i] or "") if i < len(feedbacks) else ""
            for i in range(len(answers_of(doc)))
        ],
    )


def ids_filter(question_ids) -> dict:
    """`{"$in": [...]}` on examination `_id` for question ids given as strings (invalid
    ones left out)."""
    return {"$in": [i for i in map(object_id_or_none, question_ids) if i is not None]}


def dedupe(docs: list[dict], key: str) -> list[dict]:
    """`$sample` may return the same document twice."""
    seen: set[str] = set()
    unique = []
    for doc in docs:
        doc_id = str(doc[key])
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc)
    return unique


# ---------- keywords before answering (`GET .../rounds/{id}/highlights/{question_id}`) ----------


def _flow_labels(flow: dict | None) -> list[str]:
    flow = flow or {}
    return [x.get("label") or "" for x in (flow.get("nodes") or []) + (flow.get("edges") or [])]


def shown_texts(public: dict) -> list[str]:
    """What a card shows before answering, outside the answer cards: the question, stem,
    beat, briefing, ask and the pre-answer map's labels."""
    texts = [public.get("question") or "", public.get("stem") or "", public.get("beat") or ""]
    texts += [p.get("text") or "" for p in public.get("briefing") or []]
    texts.append((public.get("ask") or {}).get("text") or "")
    return texts + _flow_labels(public.get("map"))


def card_texts(tool: dict) -> list[str]:
    """What one answer card shows: its text, label and steps' labels."""
    return [tool.get("text") or "", tool.get("label") or ""] + _flow_labels(tool.get("steps"))


def context_phrases(phrases: list[str], public: dict) -> list[str]:
    """The keywords a player may see before answering: those the card already shows
    outside its answer cards (`shown_texts`) that point at no card (they occur in
    every answer card or in none). The others are left out: a keyword found in some
    cards only marks those (most often the correct one), and one found nowhere the card
    shows comes from the explanation and names the fix. So these give context, never
    the answer."""
    tools = public.get("tools") or []
    shown = shown_texts(public)
    kept = []
    for phrase in phrases:
        pattern = phrase_pattern(phrase)
        if pattern is None or not any(pattern.search(t) for t in shown):
            continue
        hits = sum(any(pattern.search(t) for t in card_texts(tool)) for tool in tools)
        if hits in (0, len(tools)):
            kept.append(phrase)
    return kept
