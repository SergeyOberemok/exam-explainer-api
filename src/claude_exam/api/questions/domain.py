"""What a stored question is, without a database: its answers, its key, and whether the
game can play it. The one place that reads `correct_response`."""

from claude_exam.api.questions import hold

# The pipeline takes a question with up to this many answers (as `QuestionCreate`): it
# decomposes and composes each answer, whatever their number.
MAX_STORED_ANSWERS = 10

# The game has one card and one key per answer. A client says how many cards it can lay
# out (`max_answers` on a round, the search and the counts, 2..GAME_MAX_ANSWERS_LIMIT);
# one that doesn't gets this many, and a composed question with more is stored but not
# served to it (`card_repository.served_query`).
GAME_MAX_ANSWERS = 4

GAME_MAX_ANSWERS_LIMIT = 6

# A multi-select question ("Select TWO") is played as a discovery: one card per pick,
# the first `picks_needed` picks scored all or nothing.
MULTI_SELECT = "multi-select"

MIN_WRONG_FOR_MULTI = 2


def letter_to_index(letter: object) -> int:
    """'a' -> 0, 'b' -> 1, ...; -1 for anything that isn't a single letter
    (correct_response stores option letters, but stored data may be malformed)."""
    s = letter.strip().lower() if isinstance(letter, str) else ""
    return ord(s) - ord("a") if len(s) == 1 else -1


def letter(index: int) -> str:
    """0 -> 'A', 1 -> 'B', ...: how an answer is named in a prompt."""
    return chr(65 + index)


def answers_of(doc: dict) -> list:
    return (doc.get("prompt") or {}).get("answers") or []


def correct_indices(doc: dict) -> list[int]:
    count = len(answers_of(doc))
    return sorted({i for i in map(letter_to_index, doc.get("correct_response") or []) if 0 <= i < count})


def is_multi_select(doc: dict) -> bool:
    return (doc.get("assessment_type") or "") == MULTI_SELECT


def picks_needed(doc: dict) -> int:
    """How many cards a player picks to answer: the number of correct answers."""
    return len(correct_indices(doc))


def has_valid_key(doc: dict) -> bool:
    """2..MAX_STORED_ANSWERS answers and either exactly one correct answer, or a
    multi-select question with several correct ones and at least `MIN_WRONG_FOR_MULTI`
    wrong ones (so the discovery and the 50/50 still mean something). What the pipeline
    needs to compose a question; the game serves fewer answers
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
