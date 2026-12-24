"""Why a pipeline step refuses to run or to store, apart from model failures
(`llm.errors`). None of these is retried by a job: asking again cannot help."""

from claude_exam.api.core.errors import ApiError


class NotProcessable(ApiError):
    """The question cannot go through this step as it is (no answers, no answer key, no
    objectives for its section, a scenario no chapter claims, not ready for the game)."""

    status_code = 422
    code = "not_processable"
    detail = "the question cannot go through this step"


class NeedsStep(ApiError):
    """A dry run step whose input an earlier step of the same run did not produce."""

    status_code = 409
    code = "needs_step"
    detail = "run the step this one needs first"


class StepDisabled(ApiError):
    """The step is switched off (`PIPELINE_DISABLED_STEPS`)."""

    status_code = 409
    code = "step_disabled"
    detail = "this step is switched off (PIPELINE_DISABLED_STEPS)"


class JobRunning(ApiError):
    """A route that asks the model on its own shares the job lock: while a job runs it
    answers this instead of waiting."""

    status_code = 409
    code = "job_running"
    detail = "a simplification job is running; retry when it has finished"


class JobNotFound(ApiError):
    status_code = 404
    code = "job_not_found"
    detail = "job not found"
