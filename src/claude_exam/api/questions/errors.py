"""Why a question request failed."""

from claude_exam.api.core.errors import ApiError


class QuestionNotFound(ApiError):
    # Also the game's code (`game/errors.py` imports it): part of the Unity contract.
    status_code, code, detail = 404, "question_not_found", "question not found"


class DuplicateQuestion(ApiError):
    status_code, code, detail = (
        409,
        "question_duplicate",
        ("the bank already holds a question with this text and these answers"),
    )


class InvalidImport(ApiError):
    """An uploaded practice-exam file that is not what an import reads."""

    status_code, code, detail = 400, "invalid_import", "invalid practice-exam file"
