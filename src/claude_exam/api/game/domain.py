"""Pure game rules and mappings: no database, no HTTP.

Questions come from `examination` (id in `_id`); the pipeline's records name them by
`question_id`, the examination id as a *string*, so the code always joins through
`str(_id)`.
"""

import logging
import random

from claude_exam.api.core.ids import object_id_or_none
from claude_exam.api.core.text import phrase_pattern

logger = logging.getLogger(__name__)

# A round is dropped this long after it was last played or resumed (TTL on `touched_at`).
ROUND_TTL_SECONDS = 30 * 24 * 60 * 60
# A round starts with this many 50/50 charges and never holds more.
FIFTY_FIFTY_CHARGES = 3
# This many correct answers in a row give one spent charge back.
STREAK_FOR_CHARGE = 3
FIFTY_FIFTY_ELIMINATES = 2
# Upper bound on questions in one round (start, batches and search adds together). Keeps
# a round document far below MongoDB's 16 MB limit (an entry is a few KB at most).
MAX_ROUND_QUESTIONS = 500
# `$sample` runs on the pre-filter and `is_playable` has the last word, so ask for more
# than needed and trim: a round then rarely comes back short.
OVERSAMPLE_FACTOR = 2
# The `assessment_type` a client sends to be served every kind of question (single and
# multi-select mixed); empty leaves multi-select out, any other value is an exact match.
ASSESSMENT_ANY = "any"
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
