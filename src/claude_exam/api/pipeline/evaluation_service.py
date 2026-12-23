"""What the prompt evaluation page does with one question (`routers/evaluate.py`): show it
with what the pipeline stored, and run steps on it, either as a dry run (`preview.run_dry`:
computed in memory, nothing written) or, with `persist`, for real (each step a one-question
job through `PipelineService.run_job_now`, so its records are written).

The models of the page's requests and stream live here, next to the only code that builds
them (`preview.DRY_STAGES`, their default, would make `schemas.jobs` import the pipeline).
"""

import time
from collections.abc import AsyncIterator
from typing import Any, get_args

from pydantic import BaseModel, Field

from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.pipeline import hold
from claude_exam.api.pipeline.highlights import contrast_of
from claude_exam.api.pipeline.hold_service import HoldService
from claude_exam.api.pipeline.preview import DRY_STAGES, Result, original_view, run_dry
from claude_exam.api.pipeline.records_service import QuestionRecords
from claude_exam.api.pipeline.service import PipelineService
from claude_exam.api.pipeline.stages import STAGES
from claude_exam.api.schemas.jobs import JobStage


class EvaluationView(BaseModel):
    original: dict[str, Any]
    stored: dict[str, Any]


class EvaluationRunRequest(BaseModel):
    stages: list[JobStage] = Field(default_factory=lambda: list(DRY_STAGES), min_length=1)
    model: ModelId = DEFAULT_MODEL
    persist: bool = Field(
        default=False,
        description="a real run: the steps write their records (any step of the full job)",
    )
    force: bool = Field(
        default=False, description="with persist: redo steps whose result is current"
    )


class EvaluationEvent(BaseModel):
    """One line of the run's stream: a finished step and the result so far, then a last
    line with `stage: "done"`."""

    stage: str
    status: str
    tokens: int = 0
    # Model replies the step needed (0: no model call, or not known, as in a saving run).
    attempts: int = 0
    seconds: float = 0
    detail: str = ""
    warnings: list[str] = []
    result: dict[str, Any]


class EvaluationOptions(BaseModel):
    stages: list[str]
    dry_stages: list[str]
    models: list[str]
    default_model: str


class EvaluationService:
    def __init__(
        self,
        records: QuestionRecords,
        pipeline: PipelineService,
        holds: HoldService,
        llm: InterrogationService,
    ) -> None:
        self.records, self.pipeline, self.holds, self.llm = records, pipeline, holds, llm

    @staticmethod
    def options() -> EvaluationOptions:
        """The steps (in pipeline order) and the models the page offers."""
        return EvaluationOptions(
            stages=list(STAGES["full"]),
            dry_stages=list(DRY_STAGES),
            models=list(get_args(ModelId)),
            default_model=DEFAULT_MODEL,
        )

    async def view(self, doc: dict) -> EvaluationView:
        """The original question (with its key, whether it is held and the steps it
        still needs) and what the pipeline stored for it."""
        stored = await self.records.load(str(doc["_id"]))
        result = Result.from_records(
            doc,
            stored.decomposition,
            stored.game_question,
            stored.entity_catalog,
            stored.entity_links,
            contrast_of(stored.problems, stored.title),
        )
        return EvaluationView(
            original={
                **original_view(doc, stored.story, stored.objectives),
                "held": hold.is_held(doc),
                "missing": await self.holds.missing(doc),
            },
            stored=result.as_json(doc),
        )

    async def run(self, doc: dict, request: EvaluationRunRequest) -> AsyncIterator[EvaluationEvent]:
        """Runs `request.stages` in order, one event per step as it finishes, then
        `done`. The caller checks the job lock before a persisting run starts."""
        steps = self._persist(doc, request) if request.persist else self._dry(doc, request)
        async for event in steps:
            yield event

    async def _dry(self, doc: dict, request: EvaluationRunRequest) -> AsyncIterator[EvaluationEvent]:
        stored = await self.records.load(str(doc["_id"]))
        result = Result.from_records(
            doc,
            stored.decomposition,
            entity_catalog=stored.entity_catalog,
            entity_links=stored.entity_links,
            contrast=contrast_of(stored.problems, stored.title),
            case=stored.case,
            explainer=stored.explainer,
        )
        async for step in run_dry(
            self.llm,
            doc,
            result,
            stored.story,
            request.stages,
            request.model,
            objectives_record=stored.objectives,
        ):
            yield EvaluationEvent(**step, result=result.as_json(doc))
        yield EvaluationEvent(stage="done", status="done", result=result.as_json(doc))

    async def _persist(
        self, doc: dict, request: EvaluationRunRequest
    ) -> AsyncIterator[EvaluationEvent]:
        """Each step is a one-question job (the path of the import and the backfill), so
        its result is written; after each step the stored records are read back."""
        for stage in request.stages:
            started = time.monotonic()
            job = await self.pipeline.run_job_now(
                "evaluate", [doc["_id"]], request.model, "full", not request.force, (stage,)
            )
            error = next((e for e in job.errors if e.stage == stage), None)
            yield EvaluationEvent(
                stage=stage,
                status=f"failed {error.status_code}" if error else "ok or current",
                seconds=round(time.monotonic() - started, 1),
                detail=error.detail if error else "",
                result=(await self._stored(doc)).as_json(doc),
            )
        yield EvaluationEvent(
            stage="done", status="done", result=(await self._stored(doc)).as_json(doc)
        )

    async def _stored(self, doc: dict) -> Result:
        stored = await self.records.load(str(doc["_id"]))
        result = Result.from_records(
            doc,
            stored.decomposition,
            stored.game_question,
            stored.entity_catalog,
            stored.entity_links,
            contrast_of(stored.problems, stored.title),
        )
        result.beat = (stored.story or {}).get("beat") or ""
        return result
