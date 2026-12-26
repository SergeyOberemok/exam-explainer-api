"""The MongoDB collections the API uses, by name: the one list of them. Each is touched
only by its repository (`questions/repository.py`, `pipeline/records.py`,
`pipeline/jobs.py`, `game/*repository.py`, `findings/repository.py`); `indexes.py`
creates their indexes."""

# The question bank (`QuestionRepository`).
EXAMINATION = "examination"
# The records the pipeline derives, one per question (`pipeline/records.py`).
OBJECTIVES = "question_objectives"
STORY = "question_story"
DECOMPOSITION = "question_decomposition"
CASE = "question_case"
EXPLAINER = "question_explainer"
# How good the texts read before answering are (`.claude/rules/quality.md`): the documentation
# passages of a question, what a reader must be told, the scores, and the prompt trials.
EVIDENCE = "question_evidence"
NEEDS = "question_needs"
QUALITY = "question_quality"
QUALITY_RUNS = "quality_runs"
QUESTION_LINKS = "question_links"
CAMPAIGNS = "campaigns"
# The theme the game shows (one document: company and chapter texts; `themes/`), written
# with `campaigns` by `scripts/load_campaign.py`. Without it the built-in theme is shown.
GAME_THEME = "game_theme"
# The composed game documents (`compose.py`; the game reads them through `CardRepository`).
GAME_QUESTION = "game_question"
# Game rounds (`RoundRepository`, expire 30 days after they were last played).
ROUNDS = "game_rounds"
# The questions each (anonymous) player has learned (`LearnedRepository`): kept until the
# player resets them.
LEARNED = "learned_questions"
# When each player last reset what they learned, per exam ("" for every exam), so a
# repeat of an answer given before the reset doesn't mark its question again.
LEARNED_RESETS = "learned_resets"
# The marks players put on a question's texts, "needs review" or "needs update"
# (`FlagRepository`): examples for improving them, kept by `scripts/reset_db.py`.
QUESTION_FLAGS = "question_flags"
# Pipeline jobs (`JobRepository`).
JOBS = "simplification_jobs"
# What the study vault's improvement passes found, pushed after each pass
# (`findings/repository.py`): curated, not derived, so `scripts/reset_db.py` keeps them.
PROBLEMS = "problems"
QUESTION_FINDINGS = "question_findings"
# Each problem's permanent crate colour in the game, given at its first push and never
# changed or reused (append-only: a removed problem keeps its slot, should it come back).
PROBLEM_COLOURS = "problem_colours"
# The capability map: domains and capabilities with the problems placed under them, and how
# the domains depend on each other (one document, pushed with the pass; curated too).
CAPABILITY_MAP = "capability_map"
# The entity catalog: the recurring Claude entities, scene classes and action classes a
# question's cast and events are linked to (one document, pushed with the pass; curated).
# Each question's links are on its `question_findings` record (`entities`).
ENTITY_CATALOG = "entity_catalog"
# The curated relations between problem hubs and between learning objectives (one
# document, pushed with the pass from Wiki/relations.json; curated; the knowledge graph's
# core, `knowledge/graph.py`).
KNOWLEDGE_RELATIONS = "knowledge_relations"
