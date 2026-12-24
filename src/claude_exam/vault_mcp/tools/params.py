"""The filters several tools take, and the annotation of a tool that only reads."""

from typing import Annotated

from mcp.types import ToolAnnotations
from pydantic import Field

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)

Kind = Annotated[
    str | None,
    Field(description="question, objective, chapter, problem, story, campaign, synthesis, overview or index"),
]
SectionKind = Annotated[
    str | None,
    Field(
        description="Chunk kind: case, answer, option, misconception, explainer (the question in "
        "simple words), playthrough, "
        "resolution, notes, overview, section or synthesis; entity or action for the "
        "cards' cast members and actions (left out unless asked for)"
    ),
]
WrongOnly = Annotated[
    bool, Field(description="Only wrong answer options (their text, why wrong, misconception).")
]
Chapter = Annotated[str | None, Field(description="A chapter title, as `catalog` lists.")]
Objective = Annotated[str | None, Field(description="An objective title, as `catalog` lists.")]
