"""What the study vault's improvement passes found (`findings/service.py`): the problem
groups, and each question's title, tags and problems. Read-only: a pass is pushed by
`scripts/push_findings.py`, which would overwrite anything written here."""

from fastapi import APIRouter, Depends

from claude_exam.api.dependencies import FindingsServiceDep
from claude_exam.api.schemas.findings import (
    ProblemGroup,
    ProblemGroupList,
    QuestionFindings,
)
from claude_exam.api.security import require_api_key

# Problems list question ids next to synthesis that names the answers, so the routes need
# the API key when one is configured, like the other study routes.
router = APIRouter(tags=["findings"], dependencies=[Depends(require_api_key)])


@router.get("/problems")
async def list_problems(service: FindingsServiceDep) -> ProblemGroupList:
    """Every problem group, in the vault's order."""
    return await service.problem_list()


@router.get("/problems/{key}")
async def get_problem(key: str, service: FindingsServiceDep) -> ProblemGroup:
    """One problem group by its stable key (404 `problem_not_found`)."""
    return await service.problem(key)


@router.get("/questions/{question_id}/findings")
async def get_question_findings(question_id: str, service: FindingsServiceDep) -> QuestionFindings:
    """A question's title and tags from the vault and the problems that list it (404
    `question_not_found`; a question no pass has named has `title: null`)."""
    return await service.question(question_id)
