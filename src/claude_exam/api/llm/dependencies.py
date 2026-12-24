"""The model provider, and the parameters of a route that asks a model."""

from typing import Annotated

from fastapi import Depends, Query, Request

from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ModelId

ModelIdQuery = Annotated[ModelId, Query(description="Model the job or call uses")]
MaxTokensQuery = Annotated[int | None, Query(ge=1, description="Token limit for the reply")]


async def get_llm(request: Request) -> InterrogationService:
    """The model provider the pipeline asks (`llm.providers.build_llm`)."""
    return request.app.state.llm


LlmDep = Annotated[InterrogationService, Depends(get_llm)]
