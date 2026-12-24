"""The steps that are built on a decomposition and stored on its record: reading what they
start from, writing their result, and the empty fields that clear a result when what it was
built on is written again."""

from pydantic import BaseModel

from claude_exam.api.content.schemas import DecompositionRecord, QuestionDecomposition
from claude_exam.api.content.stored import read_decomposition
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.llm.types import CallMeta
from claude_exam.api.pipeline.records import DecompositionRepository

# What a record holds of each step built on the decomposition once what it was built
# from is gone. Every one is written with each decomposition.
# The icons the old icon step picked for the decomposition's ids (the step is gone; its
# stored picks are only read, by `content/entity_catalog.py`, and go with the ids they name).
NO_ICONS: dict = {"icons": None, "icons_ica": None, "icons_input_key": None}

# The pre-answer flow (`flow.py`).
NO_FLOW: dict = {"flow": None, "flow_ica": None, "flow_input_key": None}

# What a record holds of the briefing (`briefing.py`) once the decomposition it was
# built from is gone: written with every decomposition.
NO_BRIEFING: dict = {"parts": [], "briefing_input_key": None}

# The same for the visual entities (`entities.py`). An empty `entities` is "not built":
# built ones always carry their lists.
NO_ENTITIES: dict = {"entities": {}, "entities_input_key": None}

# What a record holds of the answer steps (`option_flows.py`) once the decomposition
# they were drawn from is gone: written with every decomposition (only).
NO_OPTION_FLOWS: dict = {
    "option_flows": None,
    "option_flows_ica": None,
    "option_flows_input_key": None,
}

# What a record holds of the background (`background.py`) once the decomposition it was
# written from is gone: written with every decomposition (only).
NO_BACKGROUND: dict = {"background": None, "background_ica": None, "background_input_key": None}

# The check of the background (`background_check.py`): writing a background clears it.
NO_BACKGROUND_CHECK: dict = {
    "background_check": None,
    "background_check_ica": None,
    "background_check_input_key": None,
}

# The same for the analogy (`analogy.py`) and its payoff (`analogy_payoff.py`); writing an
# analogy clears its payoff too.
NO_ANALOGY: dict = {"analogy": None, "analogy_ica": None, "analogy_input_key": None}

NO_ANALOGY_PAYOFF: dict = {
    "analogy_payoff": None,
    "analogy_payoff_ica": None,
    "analogy_payoff_input_key": None,
}


async def decomposed_record(store: DecompositionRepository, doc: dict) -> tuple[dict, QuestionDecomposition]:
    """The question's record and its decomposition; `MissingInput` (404) without a current one."""
    record = await store.current(doc)
    decomposition = read_decomposition(record, doc)
    if decomposition is None:
        raise MissingInput("question has no current decomposition")
    return record, decomposition


async def store_result(
    store: DecompositionRepository,
    record: dict,
    field: str,
    result: BaseModel,
    meta: CallMeta | None,
    key: str,
    *,
    what: str,
    clears: dict | None = None,
) -> DecompositionRecord:
    """Writes a step's `result` with its call (None when it needed none) and input key on
    the `record` it was built from, unless that was rewritten meanwhile (409: the result
    names its ids). `clears`: the empty fields of the steps built on the old result."""
    stored = await store.set_if_unchanged(
        record,
        {
            field: result.model_dump(),
            f"{field}_ica": meta.model_dump() if meta is not None else None,
            f"{field}_input_key": key,
            **(clears or {}),
        },
        conflict=f"decomposition changed while {what}; retry",
    )
    return DecompositionRecord(**stored)
