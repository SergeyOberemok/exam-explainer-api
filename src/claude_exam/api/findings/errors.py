"""Why a findings request failed."""

from claude_exam.api.core.errors import ApiError


class ProblemNotFound(ApiError):
    status_code, code, detail = 404, "problem_not_found", "problem not found"


class FindingInvalid(ApiError):
    """A pushed vault pass that breaks a rule; nothing of it was written."""

    status_code, code, detail = 422, "finding_invalid", "invalid findings"

    def __init__(self, faults: list[str]) -> None:
        self.faults = faults
        super().__init__(f"{len(faults)} fault(s): " + "; ".join(faults))


class TitleTaken(ApiError):
    """A title another stored question or problem holds (the unique index caught it)."""

    status_code, code, detail = 409, "title_taken", "the title is taken"
