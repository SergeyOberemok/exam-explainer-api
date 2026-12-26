"""Which model judges."""

from claude_exam.api.llm.types import ModelId

# Not the model that writes the texts (Sonnet): a model likes what it would have written.
JUDGE_MODEL: ModelId = "claude-opus-5-5"
