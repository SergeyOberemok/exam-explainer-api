"""`/examination/flags`: reading and closing the marks players put on a question's texts
(`flags.py`). A study route behind the API key: a mark keeps texts shown only after the
answer. Players mark through `/v2/game/questions/{id}/flag` (`router.py`)."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query

from claude_exam.api.core.security import require_api_key
from claude_exam.api.game.dependencies import FlagServiceDep
from claude_exam.api.game.schemas import QuestionFlag, QuestionFlagList

router = APIRouter(prefix="/examination/flags", tags=["examination"], dependencies=[Depends(require_api_key)])


@router.get("")
async def list_flags(
    service: FlagServiceDep,
    state: Literal["", "needs_review", "needs_update"] = "",
    open_only: Annotated[bool, Query(alias="open", description="Leave out resolved marks")] = True,
) -> QuestionFlagList:
    """The marks, newest first, each with the texts it was put on and whether they were
    rewritten since."""
    return await service.list(state, open_only)


@router.post("/{flag_id}/resolve")
async def resolve_flag(flag_id: str, service: FlagServiceDep) -> QuestionFlag:
    """Close a mark; the player marking the question again opens it. 404 `flag_not_found`."""
    return await service.resolve(flag_id)
