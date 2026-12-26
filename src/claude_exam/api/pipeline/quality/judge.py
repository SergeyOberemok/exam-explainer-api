"""Which model judges."""

from claude_exam.api.llm.types import ModelId
from claude_exam.api.pipeline.errors import NotProcessable

# Not the model that writes the texts (Sonnet): a model likes what it would have written.
JUDGE_MODEL: ModelId = "claude-opus-5-5"


def require_judge(model_id: str) -> None:
    """Refuses to store what another model judged: the input key does not name the model, so
    its scores would count as current next to the judge's."""
    if model_id != JUDGE_MODEL:
        raise NotProcessable(
            f"the quality steps are judged by {JUDGE_MODEL}, not {model_id}: name that model"
        )
