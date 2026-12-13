"""An upload of a practice-exam file, end to end: read the file, store the questions the
bank does not hold (`QuestionService`), then start the pipeline job for them
(`PipelineService`). This is the one place where "questions stored" leads to "pipeline
started"; creating a single question (`POST /questions/`) starts nothing.
"""

import json

from claude_exam.api.llm.types import ModelId
from claude_exam.api.pipeline.service import PipelineService
from claude_exam.api.questions.errors import InvalidImport
from claude_exam.api.questions.mappers import import_kind, to_documents
from claude_exam.api.questions.service import QuestionService
from claude_exam.api.schemas.questions import ImportResult


def read_results(raw: bytes) -> list[dict]:
    """The `results` items of an uploaded file; `InvalidImport` (400) when the file is
    not a JSON object with a `results` array of objects."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidImport(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidImport("expected a top-level JSON object")
    results = data.get("results")
    if not isinstance(results, list):
        raise InvalidImport("expected a top-level 'results' array")
    if not all(isinstance(item, dict) for item in results):
        raise InvalidImport("each item in 'results' must be an object")
    return results


class IngestService:
    def __init__(self, questions: QuestionService, pipeline: PipelineService) -> None:
        self.questions = questions
        self.pipeline = pipeline

    async def import_file(
        self,
        raw: bytes,
        source: str,
        *,
        model_id: ModelId,
        simplify: bool = True,
        manual: bool = False,
        dry_run: bool = False,
        kind: str | None = None,
    ) -> ImportResult:
        """Import the file's questions as questions of `kind` (else the exam its file
        name names; `mappers.import_kind`). `dry_run` stores nothing and only reports;
        `manual` stores them held and starts no job; otherwise, unless `simplify` is
        false, a "full" job runs for the new questions."""
        exam = import_kind(source, kind)
        documents, unmapped = to_documents(read_results(raw), source, exam)
        if dry_run:
            report = await self.questions.plan(documents)
            return ImportResult(
                source=source, inserted=0, dry_run=True, unmapped=unmapped, **report
            )

        inserted_ids, report = await self.questions.import_documents(documents, manual)
        job_id = None
        if simplify and not manual:
            job_id = await self.pipeline.start_job(source, inserted_ids, model_id, "full")
        return ImportResult(
            source=source,
            inserted=len(inserted_ids),
            job_id=job_id,
            manual=manual,
            unmapped=unmapped,
            **report,
        )
