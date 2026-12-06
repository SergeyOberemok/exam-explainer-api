"""The question bank: import reports, questions and the study search."""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    TypeAdapter,
    model_validator,
)

from claude_exam.api.kinds import ARCHITECT, DEVELOPER, QuestionKind, kind_of

# The stored `examination` document (`questions/repository.py` has the layout), as one
# model per kind of question (`kinds.py`). `questions/mappers.py` brings every imported
# item to it, and the import validates each document with `EXAM_QUESTION` before
# storing anything. The discriminator is a callable (`kinds.kind_of`), so a document
# stored before `kind` existed reads as an architect question. Fields the pipeline adds
# later (`text_hash`, `source`, a hold) are allowed through.


class StoredPrompt(BaseModel):
    model_config = ConfigDict(extra="allow")

    question: str
    answers: list[str] = Field(min_length=2)
    # One per answer ("" where the source gives none).
    feedbacks: list[str] = []
    explanation: str = ""

    @model_validator(mode="after")
    def _aligned(self) -> "StoredPrompt":
        if self.feedbacks and len(self.feedbacks) != len(self.answers):
            raise ValueError("feedbacks must have one entry per answer, or none")
        return self


class _StoredQuestion(BaseModel):
    model_config = ConfigDict(extra="allow")

    section: str
    assessment_type: str
    prompt: StoredPrompt
    # Answer letters ("a" is the first answer).
    correct_response: list[str] = Field(min_length=1)
    related_lectures: list[Any] = []


class ArchitectQuestion(_StoredQuestion):
    """`SCENARIO: <chapter paragraph> QUESTION: <stem>`; its chapter is read from the text."""

    kind: Literal["architect"] = ARCHITECT


class DeveloperQuestion(_StoredQuestion):
    """A bare stem: no chapter, placed in the story by stage alone."""

    kind: Literal["developer"] = DEVELOPER


ExamQuestion = Annotated[
    Annotated[ArchitectQuestion, Tag(ARCHITECT)] | Annotated[DeveloperQuestion, Tag(DEVELOPER)],
    Discriminator(kind_of),
]
EXAM_QUESTION: TypeAdapter = TypeAdapter(ExamQuestion)


class ImportCount(BaseModel):
    name: str
    count: int


class ImportResult(BaseModel):
    source: str
    # Questions stored by this call (0 for a dry run).
    inserted: int
    # Set when a background pipeline job was started for the import.
    job_id: str | None = None
    # True when nothing was stored: the rest of the report says what an import would do.
    dry_run: bool = False
    # True when the questions were stored held for manual processing (`hold.py`).
    manual: bool = False
    # Questions that would be (or were) stored: in the file, and not a duplicate.
    new: int = 0
    # Left out: the same question and answers are already stored, or occur earlier in
    # the file.
    duplicates: int = 0
    # New questions the game cannot play (not pick-one with 2-4 answers, or held). They
    # are stored and processed, for the study routes; one with more answers than the game
    # serves is composed and waits for the client (`game.domain.GAME_MAX_ANSWERS`).
    unplayable: int = 0
    # New questions per chapter the text names, and how many have no scenario
    # paragraph (the story step picks their chapter).
    chapters: list[ImportCount] = []
    without_scenario: int = 0
    # Scenario paragraphs no chapter claims (the start of each): these questions get
    # no story until `scenario_catalog.py` has a chapter for them.
    unknown_scenarios: list[ImportCount] = []
    # Sections without objectives in `objective_catalog.py`: not tagged until added.
    unknown_sections: list[ImportCount] = []
    # New questions per kind (`kinds.py`); a kind without chapters is not counted in
    # `without_scenario`.
    kinds: list[ImportCount] = []
    # Items of the file whose structure the mapper could not bring to the stored one
    # (`questions/mappers.py`: an explanation that does not split per answer). They are
    # stored as they came, with empty feedbacks.
    unmapped: int = 0


class QuestionSummary(BaseModel):
    id: str
    kind: QuestionKind = ARCHITECT
    section: str
    assessment_type: str
    source: str
    question: str


class Question(QuestionSummary):
    answers: list[str]
    feedbacks: list[str]
    correct_response: list[str]
    explanation: str
    related_lectures: list[Any]


class QuestionCreate(BaseModel):
    """The body of `POST /questions/`: one question, shaped like an item of an imported
    practice-exam file. It is stored as the import stores one (HTML stripped,
    `text_hash` set)."""

    section: str = Field(min_length=1, max_length=200)
    assessment_type: str = Field(default="multiple-choice", max_length=100)
    source: str = Field(default="api", min_length=1, max_length=300)
    kind: QuestionKind = ARCHITECT
    question: str = Field(min_length=1, max_length=20_000)
    answers: list[Annotated[str, Field(min_length=1, max_length=5_000)]] = Field(
        min_length=2, max_length=10
    )
    # One per answer, or none.
    feedbacks: list[Annotated[str, Field(max_length=5_000)]] = []
    # Answer letters ("a" is the first answer).
    correct_response: list[Annotated[str, Field(pattern=r"^[a-z]$")]] = Field(min_length=1)
    explanation: str = Field(default="", max_length=20_000)
    related_lectures: list[Any] = []

    @model_validator(mode="after")
    def _aligned(self) -> "QuestionCreate":
        if self.feedbacks and len(self.feedbacks) != len(self.answers):
            raise ValueError("feedbacks must have one entry per answer, or none")
        out_of_range = [
            c for c in self.correct_response if ord(c) - ord("a") >= len(self.answers)
        ]
        if out_of_range:
            raise ValueError(f"correct_response names no answer: {', '.join(out_of_range)}")
        return self

    def as_item(self) -> dict:
        """The question as an item of an imported file (`normalize_result` reads it)."""
        return {
            "kind": self.kind,
            "section": self.section,
            "assessment_type": self.assessment_type,
            "prompt": {
                "question": self.question,
                "answers": list(self.answers),
                "feedbacks": list(self.feedbacks),
                "explanation": self.explanation,
            },
            "correct_response": list(self.correct_response),
            "related_lectures": list(self.related_lectures),
        }


# Question search. Unlike the /game models, these DO carry the answer key: they back
# the study skills (look up the answer / explanation for a question), not the game.
class SearchHit(BaseModel):
    id: str
    # MongoDB textScore; higher is a better match.
    score: float
    section: str
    assessment_type: str
    question: str
    answers: list[str]
    # Text of the correct answer(s), resolved from `correct_response` letters.
    correct_answers: list[str]
    explanation: str


class SearchResponse(BaseModel):
    items: list[SearchHit]
    total: int


# Long enough for a whole pasted question (with its scenario paragraph, ~1.2k chars).
SEARCH_TEXT_MAX = 2000


class SearchRequest(BaseModel):
    """The body of `POST /v1/search/...`: the same fields as the GET query, for texts
    too long for a URL (a pasted question, percent-encoded, can pass a proxy's limit)."""

    q: str = Field(min_length=2, max_length=SEARCH_TEXT_MAX)
    # Empty means any: JsonUtility writes "" for an unset string, never null.
    section: str = Field(default="", max_length=200)
    assessment_type: str = Field(default="", max_length=100)
    limit: int = Field(default=5, ge=1, le=50)


class QuestionPage(BaseModel):
    items: list[QuestionSummary]
    total: int
    offset: int
    limit: int
