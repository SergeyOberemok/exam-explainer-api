from typing import Annotated

from fastapi import Depends

from claude_exam.api.evaluation.service import EvaluationService
from claude_exam.api.llm.dependencies import LlmDep
from claude_exam.api.pipeline.dependencies import HoldServiceDep, PipelineServiceDep, QuestionRecordsDep


async def get_evaluation_service(
    records: QuestionRecordsDep,
    pipeline: PipelineServiceDep,
    holds: HoldServiceDep,
    llm: LlmDep,
) -> EvaluationService:
    """The prompt evaluation page (`evaluation/service.py`)."""
    return EvaluationService(records, pipeline, holds, llm)


EvaluationServiceDep = Annotated[EvaluationService, Depends(get_evaluation_service)]
