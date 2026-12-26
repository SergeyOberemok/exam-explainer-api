"""What the quality steps ask, answer and store (`steps/needs.py`, `steps/measure.py`,
`quality/`)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from claude_exam.api.llm.types import CallMeta

TextField = Literal["problem", "fact"]
ClaimVerdict = Literal["supported", "contradicted", "not_found", "general"]
PartKind = Literal["have", "trouble", "goal", "condition"]
FaultKind = Literal[
    "contradicted",
    "not_found",
    "vital_missing",
    "missing",
    "undocumented",
    "part_missing",
    "invented_name",
    "name_missing",
    "given_away",
]
# Where a fault is repaired: the text, the facts catalog, or the choice of passages.
GoesTo = Literal["rewrite", "documentation", "evidence"]


class DocPassage(BaseModel):
    """A passage of an official page, as `rag/docs.py` picked it."""

    url: str
    section: str
    text: str
    fetched: str
    hash: str


class QuestionEvidence(BaseModel):
    """Record stored in `question_evidence`: the documentation passages of a question,
    chosen by `scripts/quality.py evidence` (the search index is not part of the API)."""

    question_id: str
    text_hash: str
    passages: list[DocPassage]
    created_at: datetime
    updated_at: datetime


class Cite(BaseModel):
    """Where a statement stands: the id of a source and the words in it."""

    source: str
    quote: str


class NeedReply(BaseModel):
    text: str
    vital: bool
    # The letters of the options it helps to judge.
    options: list[str]
    cites: list[Cite]


class PartReply(BaseModel):
    kind: PartKind
    text: str


class ConflictReply(BaseModel):
    """A documentation source that says the answer key is wrong."""

    source: str
    quote: str
    reason: str


class NeedsReply(BaseModel):
    needs: list[NeedReply]
    parts: list[PartReply]
    names: list[str]
    conflicts: list[ConflictReply]


class Need(NeedReply):
    id: str


class Part(PartReply):
    id: str


class QuestionNeeds(BaseModel):
    """Record stored in `question_needs`: what a reader must be told to judge the options,
    written without seeing our texts. Part of the answer key."""

    question_id: str
    text_hash: str
    needs: list[Need]
    parts: list[Part]
    names: list[str]
    conflicts: list[ConflictReply] = []
    # Needed facts a catalog fact or a passage supports / needed facts.
    evidence_recall: float
    input_key: str | None = None
    ica: CallMeta
    created_at: datetime
    updated_at: datetime


class ClaimReply(BaseModel):
    field: TextField
    # The words of the text the claim is made with.
    quote: str
    # The claim as a statement that can be checked alone.
    text: str
    verdict: ClaimVerdict
    # "" for a claim found nowhere and a general one.
    source: str
    source_quote: str
    reason: str


class ToldReply(BaseModel):
    """Whether the texts tell a needed fact or part, by its id, and with which words."""

    id: str
    told: bool
    quote: str


class KeptBackReply(BaseModel):
    passes: bool
    quote: str
    reason: str


class MeasureReply(BaseModel):
    claims: list[ClaimReply]
    needs: list[ToldReply]
    parts: list[ToldReply]
    kept_back: KeptBackReply


class JudgedClaim(ClaimReply):
    pass


class JudgedNeed(BaseModel):
    id: str
    text: str
    vital: bool
    documented: bool
    told: bool
    quote: str = ""


class JudgedPart(BaseModel):
    id: str
    kind: PartKind
    text: str
    told: bool
    quote: str = ""


class QualityScores(BaseModel):
    fact_precision: float
    fact_missing: float
    summary_consistency: float
    # None: the options name no setting, command, file or model.
    entity_accuracy: float | None
    kept_back: bool
    contradicted_fact: int
    contradicted_problem: int
    vital_missing: int
    required_parts_missing: int
    invented_names: list[str]
    general_claims: int


class Fault(BaseModel):
    kind: FaultKind
    field: TextField
    what: str
    goes_to: GoesTo
    why: str


class CitedSource(BaseModel):
    """A source a verdict rests on, so that a claim can be followed to its page."""

    id: str
    kind: str
    text: str
    url: str = ""
    section: str = ""


class QuestionQuality(BaseModel):
    """Record stored in `question_quality`: the scores of a question's two texts and all they
    rest on. Part of the answer key."""

    question_id: str
    text_hash: str
    # The texts as they were judged.
    problem: str
    fact: str
    claims: list[JudgedClaim]
    needs: list[JudgedNeed]
    parts: list[JudgedPart]
    kept_back: KeptBackReply
    scores: QualityScores
    faults: list[Fault]
    sources: list[CitedSource]
    # Passages a verdict or needed fact cites / passages picked (None: none were).
    evidence_precision: float | None
    input_key: str | None = None
    ica: CallMeta
    created_at: datetime
    updated_at: datetime
