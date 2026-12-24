"""What a pipeline step is (`Step`) and what it runs with (`StepCall`). Every step module
declares one as its `STEP`; `step_table.py` puts them together."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

from claude_exam.api.content.schemas import QuestionDecomposition
from claude_exam.api.content.stored import read_decomposition
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.draft import DryCall
from claude_exam.api.pipeline.records import Records
from claude_exam.api.pipeline.schemas.jobs import JobStage
from claude_exam.api.pipeline.stores import Stores


class StepCall(NamedTuple):
    """What a step runs with: a job's or a single-step route's."""

    llm: InterrogationService
    stores: Stores
    doc: dict
    model_id: ModelId
    max_tokens: int | None = None
    # The frame re-places a model-written stage (`frame.placement`); other steps ignore it.
    restage: bool = False

    @property
    def question_id(self) -> str:
        return str(self.doc["_id"])


@dataclass(frozen=True)
class Step:
    name: JobStage
    # Where the result and its input key are stored: a `Records` field and the path of
    # the key in it.
    record: str
    key_path: str
    # The stored result, truthy once the step ran.
    result: Callable[[Records], Any]
    # The input key the step would have if it ran today (None when it can't run: an
    # input it needs is missing, or its builder refuses the question).
    expected: Callable[[dict, Records], str | None]
    # Runs the step for one question and returns what it stored. The inputs it takes
    # from the other records are read here, so a job and a single-step route run the
    # same code.
    run: Callable[[StepCall], Awaitable[Any]]
    # The step of the same job whose result it is built on: when that one fails (or
    # could not run), this one is not tried (`batch._process`). None: it runs whatever
    # happened before it.
    needs: JobStage | None = None
    # Its key is compared only while `needs` is current: the payoff finishes
    # the analogy it was written for.
    chained: bool = False
    # The game document can do without it: a held question may still lack it when it is
    # released, and `PIPELINE_DISABLED_STEPS` can switch it off.
    optional: bool = False
    # Runs the step on a `Draft`, storing nothing (`evaluation.preview.run_dry`), and
    # returns its call (None when it made none). None: the stored result is used.
    dry: Callable[[DryCall], Awaitable[CallMeta | None]] | None = None


def on_record(field: str) -> Callable[[Records], Any]:
    """The `field` of the question's decomposition record, where most steps store theirs."""
    return lambda records: (records.decomposition or {}).get(field)


def on_decomposition(
    key: Callable[[dict, Records, QuestionDecomposition], str | None],
) -> Callable[[dict, Records], str | None]:
    """An expected key that needs the question's current decomposition (None without)."""

    def expected(doc: dict, records: Records) -> str | None:
        found = read_decomposition(records.decomposition, doc)
        return None if found is None else key(doc, records, found)

    return expected


def model_step(run_and_store: Callable) -> Callable[[StepCall], Awaitable[Any]]:
    """A model step that writes on the decomposition record from the decomposition."""
    return lambda call: run_and_store(
        call.llm, call.stores.decomposition, call.doc, call.model_id, call.max_tokens
    )


def code_step(run_and_store: Callable) -> Callable[[StepCall], Awaitable[Any]]:
    """A step built in code from the decomposition record (no model call)."""
    return lambda call: run_and_store(call.stores.decomposition, call.doc)
