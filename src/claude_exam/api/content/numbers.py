"""Numbers a generated text states that its source does not."""

from claude_exam.api.content.exam_terms import lost_numbers


def invented_numbers(source: str, texts: list[str]) -> list[str]:
    """Numbers in `texts` that `source` does not contain."""
    return lost_numbers("\n".join(texts), source)
