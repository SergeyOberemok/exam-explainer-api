from typing import Annotated

from fastapi import Depends

from claude_exam.api.core import collections
from claude_exam.api.core.dependencies import DatabaseDep
from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.findings.service import FindingsService
from claude_exam.api.questions.repository import QuestionRepository


async def get_findings_service(db: DatabaseDep) -> FindingsService:
    """The vault's findings: read them (`findings/service.py`)."""
    return FindingsService(
        QuestionRepository(db[collections.EXAMINATION]),
        ProblemRepository(db[collections.PROBLEMS]),
        QuestionFindingsRepository(db[collections.QUESTION_FINDINGS]),
        ProblemColourRepository(db[collections.PROBLEM_COLOURS]),
        CapabilityMapRepository(db[collections.CAPABILITY_MAP]),
    )


FindingsServiceDep = Annotated[FindingsService, Depends(get_findings_service)]
