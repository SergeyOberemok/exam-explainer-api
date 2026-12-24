"""The ingest jobs: job modes (decomposition with its parts and entities,
objectives, story), the routes that start them, and the standalone steps.

The last test runs the same pipeline against a real MongoDB (opt-in, like
`tests/test_game_mongo.py`): TEST_MONGO_URL=mongodb://127.0.0.1:27017.
"""

import asyncio
import copy
import json
import logging
import os
import re
import secrets
from types import SimpleNamespace

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient
from pymongo import AsyncMongoClient

import fakes
from claude_exam.api.dependencies import (
    get_async_collection,
    get_async_decomposition_collection,
    get_async_entity_catalog_collection,
    get_async_game_question_collection,
    get_async_jobs_collection,
    get_async_objectives_collection,
    get_async_question_findings_collection,
    get_async_story_collection,
    get_llm,
    get_simplification_lock,
)
from claude_exam.api.errors import ApiError
from claude_exam.api.llm.errors import LlmRateLimited
from claude_exam.api.main import app
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.question_view import KeyFreeQuestion, stated_values
from claude_exam.api.pipeline.story import ICA_ORDER as STORY_ORDER
from claude_exam.api.scenario_catalog import text_hash
from claude_exam.api.schemas.decomposition import DecompositionRecord, PromptEntities
from fakes import MISSING, OverIca, get_path, matches, set_path

pytestmark = pytest.mark.anyio
MONGO_URL = os.environ.get("TEST_MONGO_URL")
MODEL = "claude-sonnet-5-5"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


# --- fakes ------------------------------------------------------------------------


class _Cursor:
    def __init__(self, docs):
        self.docs = docs

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for doc in self.docs:
            yield doc

    def sort(self, key, direction=1):
        self.docs.sort(key=lambda d: d[key], reverse=direction < 0)
        return self

    def limit(self, n):
        self.docs = self.docs[:n]
        return self


class Coll:
    """The collection operations the pipeline and its routes send (copies on read, like
    a real driver)."""

    def __init__(self, *docs):
        self.docs = [copy.deepcopy(d) for d in docs]

    def _first(self, query):
        return next((d for d in self.docs if matches(d, query)), None)

    @staticmethod
    def _apply(doc, update):
        for key, value in update.get("$set", {}).items():
            set_path(doc, key, copy.deepcopy(value))
        for key, value in update.get("$inc", {}).items():
            current = get_path(doc, key)
            set_path(doc, key, (0 if current is MISSING else current) + value)
        for key, value in update.get("$push", {}).items():
            items = value["$each"] if isinstance(value, dict) and "$each" in value else [value]
            doc.setdefault(key, []).extend(copy.deepcopy(items))
        for key in update.get("$unset", {}):
            doc.pop(key, None)

    async def find_one(self, query, projection=None):
        doc = self._first(query)
        return None if doc is None else copy.deepcopy(doc)

    def find(self, query=None, projection=None):
        return _Cursor([copy.deepcopy(d) for d in self.docs if matches(d, query or {})])

    async def count_documents(self, query):
        return sum(1 for d in self.docs if matches(d, query))

    async def insert_one(self, doc):
        doc = {"_id": ObjectId(), **copy.deepcopy(doc)}
        self.docs.append(doc)
        return SimpleNamespace(inserted_id=doc["_id"])

    async def insert_many(self, docs):
        return SimpleNamespace(inserted_ids=[(await self.insert_one(d)).inserted_id for d in docs])

    async def update_one(self, query, update):
        doc = self._first(query)
        if doc is not None:
            self._apply(doc, update)

    async def update_many(self, query, update):
        for doc in [d for d in self.docs if matches(d, query)]:
            self._apply(doc, update)

    async def delete_one(self, query):
        doc = self._first(query)
        if doc is not None:
            self.docs.remove(doc)

    async def find_one_and_update(self, query, update, upsert=False, return_document=None):
        doc = self._first(query)
        if doc is None:
            if not upsert:
                return None
            doc = {"_id": ObjectId(), **{k: v for k, v in query.items() if not isinstance(v, dict)}}
            doc.update(copy.deepcopy(update.get("$setOnInsert", {})))
            self.docs.append(doc)
        self._apply(doc, update)
        return copy.deepcopy(doc)


class FakeMongo:
    def __init__(self, examination=()):
        self.db = {
            "examination": Coll(*examination),
            "question_objectives": Coll(),
            "question_story": Coll(),
            "question_decomposition": Coll(),
            "game_question": Coll(),
            "simplification_jobs": Coll(),
            "question_findings": Coll(),
            "entity_catalog": Coll(),
            "problems": Coll(),
            "capability_map": Coll(),
            "question_case": Coll(),
            "question_explainer": Coll(),
        }

    def get_default_database(self):
        return self.db


def reply(payload):
    return {
        "choices": [{"message": {"content": json.dumps(payload)}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 7},
    }


def icons_reply():
    return {"entities": {"plan mode": "plan"}, "question": "mode", "answers": ["write", "plan"]}


def objectives_reply():
    return {
        "primary": "claude-code-planning",
        "secondary": [],
        "level": "apply",
        "tempting": [],
        "distractors": [
            {"misconception": "Auto-accepting edits keeps files unchanged.", "confused_with": None},
            None,
        ],
    }


def story_reply():
    return {
        "stage": "build",
        "win": "Reviews happen before edits.",
        "fail": "Edits land unreviewed.",
    }


_LETTER_LINE = re.compile(r"^  ([A-Z])\. (.*)$", re.MULTILINE)


def answer_letters(prompt):
    """The answer letters of the first answer list in a user message, and which of them
    is marked [CORRECT] (the resolution step's input)."""
    block = prompt.split("ANSWER", 1)[-1]
    lines = _LETTER_LINE.findall(block)
    letters = list(dict.fromkeys(letter for letter, _ in lines))
    correct = [ord(letter) - 65 for letter, text in lines if "[CORRECT]" in text]
    return letters, correct


def _fact(text):
    return {"text": text, "source_status": "inferred", "evidence": ""}


def prompt_values(prompt):
    """The values the scenario and question of a decomposition prompt state
    (`question_view.stated_values`), as a model that follows the gate carries them."""
    # The section line comes first and is not the question's.
    text = prompt.split("ANSWER OPTIONS")[0].split("\n\n", 1)[-1]
    view = KeyFreeQuestion(
        id="", section="", paragraph="", stem=text, question=text, answers=(), shared=False
    )
    return stated_values(view)


def decomposition_reply(n_answers=2, states=()):
    """A minimal decomposition that passes `decomposition_errors` for any question that
    states no value (`question_view.stated_values`; pass them as `states`, and one more
    current state names them): every item is inferred, so no evidence has to be quoted."""
    reply = _decomposition_reply(n_answers)
    if states:
        reply["context"]["current_state"].append(_fact("The question states " + ", ".join(states) + "."))
    return reply


def _decomposition_reply(n_answers):
    return {
        "question_summary": "A team must choose a working mode.",
        "question_intent": {
            "primary": "comparison",
            "secondary": [],
            "question_task": "choose the mode",
            "target_of_question": "working mode",
            "success_criteria": [],
        },
        "context": {
            "description": "A team works with an agent.",
            "current_state": [_fact("Edits land unreviewed.")],
            "desired_state": [],
        },
        "entities": [
            {
                "id": "e1",
                "name": "Agent",
                "type": "actor",
                "aliases": [],
                "description": "Does the work",
                "source_status": "inferred",
                "evidence": "",
            },
            {
                "id": "e2",
                "name": "Ambiguity",
                "type": "concept",
                "aliases": [],
                "description": "Unclear rules",
                "source_status": "inferred",
                "evidence": "",
            },
        ],
        "events": [],
        "relationships": [],
        "problem": {
            "symptoms": [_fact("Edits land unreviewed.")],
            "root_causes": [],
            "consequences": [],
            "affected_entities": ["e1"],
        },
        "conditions": [],
        "goals_and_requirements": {
            "business_goals": [],
            "behavioral_requirements": [],
            "quality_requirements": [],
            "constraints": [],
        },
        "answer_options": [
            {"index": i, "mechanism": "a proposal", "entity_ids": []} for i in range(n_answers)
        ],
        "ambiguities_and_unknowns": [],
    }


def decomposition_with_plan_mode(n_answers=2):
    """`decomposition_reply` plus an entity only answer B names, so the derived
    entities have one to draw (the default ones are not in the question's words)."""
    d = decomposition_reply(n_answers)
    d["entities"].append(
        {
            "id": "e3",
            "name": "plan mode",
            "type": "object",
            "aliases": [],
            "description": "A mode",
            "source_status": "inferred",
            "evidence": "",
        }
    )
    d["answer_options"][1]["entity_ids"] = ["e3"]
    return d


def _node(id, type, label, **kw):
    return {
        "id": id,
        "type": type,
        "label": label,
        "entity_ids": [],
        "condition_id": "",
        "source_status": "inferred",
        "is_question": False,
        "added": False,
        **kw,
    }


def _edge(source, target, **kw):
    return {
        "source": source,
        "target": target,
        "type": "next",
        "label": "",
        "source_status": "inferred",
        "added": False,
        **kw,
    }


VIEW = {"primary": "process_flow", "secondary": [], "reason": "No branching."}


def flow_reply():
    return {
        "visualization": VIEW,
        "trigger": "Work starts",
        "nodes": [
            _node("n1", "start", "Work starts"),
            _node("n2", "process", "Edits happen"),
            _node("n3", "decision", "Which mode?", is_question=True),
        ],
        "edges": [_edge("n1", "n2"), _edge("n2", "n3")],
    }


def resolution_reply(n_answers=2, correct=(1,)):
    return {
        "answer_requirements": ["No edit before review"],
        "flow": {
            "visualization": VIEW,
            "trigger": "Work starts",
            "nodes": [
                _node("n1", "start", "Work starts"),
                _node("n2", "process", "Edits happen"),
                _node("n4", "process", "Plan before editing", added=True),
                _node("n5", "end", "Reviewed changes", added=True),
            ],
            "edges": [_edge("n1", "n2"), _edge("n2", "n4", added=True), _edge("n4", "n5", added=True)],
        },
        "options": [
            {
                "index": i,
                "verdict": "correct" if i in correct else "incorrect",
                "supported_requirements": ["No edit before review"] if i in correct else [],
                "gaps": [] if i in correct else ["Edits before review"],
                "reason": "Because.",
                "consequence": "The review goes well." if i in correct else "The edits land unreviewed.",
                "impact": "success" if i in correct else "failure",
            }
            for i in range(n_answers)
        ],
        "rule": "Plan first when edits need review.",
    }


def playout_reply(n_answers=2):
    """A play-out that passes `playout_errors` for any question."""
    return {
        "options": [
            {
                "index": i,
                "beats": [
                    {"kind": "action", "text": "The team tries it."},
                    {"kind": "signal", "text": "The review log shows the result."},
                ],
                "finding": "Reviews need to come before edits.",
                "next_move": "Look at when the review happens.",
            }
            for i in range(n_answers)
        ]
    }


def option_flows_reply(n_answers=2):
    """Answer steps that pass `option_flows_errors` for any question."""
    return {
        "options": [
            {
                "index": i,
                "trigger": "The team starts",
                "nodes": [
                    _node("n1", "start", "The team starts"),
                    _node("n2", "process", "The team sets the mode"),
                    _node("n3", "end", "Mode set for the session"),
                ],
                "edges": [_edge("n1", "n2"), _edge("n2", "n3")],
            }
            for i in range(n_answers)
        ]
    }


def highlights_reply(prompt):
    """Phrases that pass the highlights gate for the question in `prompt`: a word the
    question shares with its correct answer, explanation or resolution, and one more."""
    import re as _re

    blocks = {}
    for chunk in prompt.split("\n\n"):
        title, _, body = chunk.partition(":\n")
        blocks[title.split(" (")[0].strip()] = body
    briefing = "\n".join(line.partition(": ")[2] for line in blocks.get("BRIEFING", "").splitlines())
    question = "\n".join([blocks.get("SCENARIO", ""), blocks.get("QUESTION", ""), briefing])
    correct = " ".join(line for line in blocks.get("ANSWERS", "").splitlines() if "[CORRECT]" in line)
    resolving = " ".join(
        [
            correct.replace("[CORRECT]", ""),
            blocks.get("OFFICIAL EXPLANATION", ""),
            blocks.get("RESOLUTION", ""),
        ]
    )

    small = {
        "which",
        "what",
        "this",
        "that",
        "with",
        "from",
        "rule",
        "requirement",
        "consequence",
        "correct",
        "incorrect",
        "feedback",
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "on",
        "and",
        "is",
        "its",
    }

    def runs(text):
        # Per line, so a run never straddles two texts the prompt lists apart.
        out = []
        for line in text.splitlines():
            for piece in _re.split(r"[.;:!?\"()]", line):
                words = _re.findall(r"[A-Za-z][A-Za-z_]+", piece)
                out += [
                    f"{a} {b}"
                    for a, b in zip(words, words[1:])
                    if a.lower() not in small and b.lower() not in small
                ]
        return out

    def has(text, phrase):
        return _re.search(r"(?<!\w)" + r"\s+".join(map(_re.escape, phrase.split())) + r"(?!\w)", text, _re.I)

    shared = [r for r in runs(question) if has(resolving, r)]
    first = shared[0] if shared else (runs(question) or ["the question"])[0]
    second = next(
        (
            r
            for r in runs(question) + runs(resolving)
            if r.lower() != first.lower() and not has(first, r) and not has(r, first)
        ),
        first,
    )
    return {"phrases": [first, second]}


def background_check_reply(prompt):
    """Keeps every fact the check is asked about (the numbered lines after FACTS TO CHECK)."""
    listed = prompt.split("FACTS TO CHECK:", 1)[-1]
    count = len(re.findall(r"(?m)^\s+\d+\. ", listed))
    return {"verdicts": [{"fact": n, "keep": True, "reason": ""} for n in range(1, count + 1)]}


class ScriptedIca(OverIca):
    """Answers the calls of each pipeline step from separate queues (an
    Exception item is raised); defaults to good replies once a queue is empty. Records
    the call kinds."""

    DEFAULTS = {
        "icons": icons_reply,
        "objectives": objectives_reply,
        "story": lambda: story_reply(),
        "beat": lambda: {"beat": "The team cannot agree on a working mode."},
        # No facts: always passes the gate, and leaves the briefing as it was.
        "background": lambda: {"facts": []},
        # No analogy: passes the gate, the payoff then makes no call.
        "analogy": lambda: {"setup": "", "mapping": []},
        "analogy_payoff": lambda: {"text": ""},
    }
    # Kinds whose default reply is built from the prompt.
    FROM_PROMPT = {"highlights": highlights_reply, "background_check": background_check_reply}

    def __init__(
        self,
        icons=(),
        objectives=(),
        story=(),
        beat=(),
        frame=(),
        decompose=(),
        flow=(),
        resolve=(),
        playout=(),
        option_flows=(),
        background=(),
        analogy=(),
        analogy_payoff=(),
        highlights=(),
        background_check=(),
    ):
        self.queues = {
            "icons": list(icons),
            "objectives": list(objectives),
            "story": list(story),
            "beat": list(beat),
            "frame": list(frame),
            "decompose": list(decompose),
            "flow": list(flow),
            "resolve": list(resolve),
            "playout": list(playout),
            "option_flows": list(option_flows),
            "background": list(background),
            "background_check": list(background_check),
            "analogy": list(analogy),
            "analogy_payoff": list(analogy_payoff),
            "highlights": list(highlights),
        }
        self.calls = []
        self.prompts = []
        self.max_tokens = []
        self.formats = []

    def default(self, kind, prompt, system):
        letters, correct = answer_letters(prompt)
        if kind == "frame":
            # The chapter only when the prompt asks for one (no scenario paragraph: the
            # paragraph chapters, "support" among them; a developer question in no hub:
            # the chapters placed by domain, the first one offered).
            offered = re.search(r'"scenario": "([^"]+)"', system)
            if offered:
                picked = {"scenario": "support" if '"support"' in system else offered.group(1)}
            else:
                picked = {}
            return {**picked, "stage": "build", "beat": "The team cannot agree on a working mode."}
        if kind == "decompose":
            return decomposition_reply(len(letters), states=prompt_values(prompt))
        if kind == "flow":
            return flow_reply()
        if kind == "resolve":
            return resolution_reply(len(letters), correct)
        if kind == "playout":
            return playout_reply(len(letters))
        if kind == "option_flows":
            return option_flows_reply(len(letters))
        if kind in self.FROM_PROMPT:
            return self.FROM_PROMPT[kind](prompt)
        payload = copy.deepcopy(self.DEFAULTS[kind]())
        if kind == "icons" and letters:
            # One answer icon per answer of the question asked about.
            payload["answers"] = (payload["answers"] + ["mode"] * len(letters))[: len(letters)]
        return payload

    async def chat_model(
        self, model_id, prompt, system=None, max_tokens=None, json_object=False, response_format=None
    ):
        system = system or ""
        self.formats.append((response_format or {}).get("type") or ("json_object" if json_object else None))
        kind = (
            "decompose"
            if "question decomposition engine" in system
            else "flow"
            if "You draw the flow" in system
            else "resolve"
            if "You explain the resolution" in system
            else "playout"
            if "You play out the strategies" in system
            else "option_flows"
            if "You draw the steps of each answer" in system
            else "background"
            if "You write the background knowledge" in system
            else "background_check"
            if "You check the background facts" in system
            else "analogy"
            if "You write one everyday analogy" in system
            else "analogy_payoff"
            if "You write its payoff" in system
            else "highlights"
            if "You mark the keywords" in system
            else "icons"
            if "icon catalog" in system
            else "objectives"
            if "learning objective" in system
            else "story"
            if "story of a quiz game" in system
            else "frame"
            if "You frame one multiple-choice" in system
            else "beat"
            if "the line shown just BEFORE" in system
            else None
        )
        assert kind is not None, f"unexpected ICA call: {system[:80]!r}"
        self.calls.append(kind)
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        item = self.queues[kind].pop(0) if self.queues[kind] else None
        if isinstance(item, Exception):
            raise item
        return item or reply(self.default(kind, prompt, system))


def question(**kw):
    return {
        "_id": ObjectId(),
        "section": "Domain 3",
        "assessment_type": "multiple-choice",
        "source": "x.json",
        "correct_response": ["b"],
        "related_lectures": [],
        "prompt": {
            "question": "Which mode?",
            "answers": ["acceptEdits mode", "plan mode"],
            "feedbacks": ["no", "yes"],
            "explanation": "Plan mode blocks edits.",
        },
        **kw,
    }


async def run_job(mongo, ica, ids, mode, only_missing=False):
    return await fakes.run_job(mongo.get_default_database(), ica, ids, mode, only_missing, model=MODEL)


async def decomposed(mongo, doc):
    """The question's decomposition record (with its parts, entities and icons)."""
    db = mongo.get_default_database()
    return await db["question_decomposition"].find_one({"question_id": str(doc["_id"])})


# --- job modes ---------------------------------------------------------------------


async def test_decompose_mode_stores_parts_entities_flow_and_resolution():
    q = question()
    mongo, ica = FakeMongo([q]), ScriptedIca(decompose=[reply(decomposition_with_plan_mode())])
    job = await run_job(mongo, ica, [q["_id"]], "decompose")
    # No icon call: compose draws every icon from the entity catalog.
    assert ica.calls == [
        "decompose",
        "background",
        "analogy",
        "frame",
        "flow",
        "option_flows",
        "resolve",
        "playout",
        "highlights",
    ]
    assert (job.mode, job.status, job.succeeded, job.failed) == ("decompose", "completed", 1, 0)
    record = await decomposed(mongo, q)
    # Parts and entities are built in code: no call of their own.
    assert record["parts"][-1] == {"role": "ask", "text": "Which mode?", "entity_ids": []}
    # The entities carry no icons, and no icons are picked.
    assert record["entities"]["answers"][1] == {
        "entities": [{"name": "plan mode", "kind": "object", "aliases": [], "ref": "e3", "icon": None}],
        "icon": None,
    }
    assert record["icons"] is None
    assert record["flow"] and record["resolution"]


async def test_a_failed_step_is_reported_with_its_stage_and_what_needs_it_is_not_tried():
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    ica = ScriptedIca(story=[ApiError("bad key")])
    job = await run_job(mongo, ica, [q["_id"]], "story")
    assert ica.calls == ["story"]  # no beat without a story
    assert (job.status, job.failed) == ("failed", 1)
    assert job.errors[0].stage == "story"


async def test_a_step_retries_transient_errors():
    q = question(section=TAGGABLE)
    mongo = FakeMongo([q])
    ica = ScriptedIca(objectives=[LlmRateLimited("slow down")])
    job = await run_job(mongo, ica, [q["_id"]], "objectives")
    assert ica.calls == ["objectives", "objectives"]
    assert job.succeeded == 1


async def test_a_step_does_not_retry_a_request_the_provider_refused():
    from claude_exam.api.llm.errors import LlmCutOff, LlmRejected

    for error in (LlmRejected("ICA returned 401: bad key"), LlmCutOff("cut off")):
        q = question(section=TAGGABLE)
        mongo = FakeMongo([q])
        ica = ScriptedIca(objectives=[error])
        job = await run_job(mongo, ica, [q["_id"]], "objectives")
        assert ica.calls == ["objectives"]
        assert (job.failed, job.errors[0].status_code) == (1, 502)


async def test_a_failed_reply_is_kept_on_the_jobs_error():
    from claude_exam.api.llm.errors import LlmCutOff
    from claude_exam.api.pipeline.batch import MAX_REPLY_CHARS

    cut = LlmCutOff("cut off")
    cut.reply = "x" * (MAX_REPLY_CHARS + 50)
    q = question(section=TAGGABLE)
    job = await run_job(FakeMongo([q]), ScriptedIca(objectives=[cut]), [q["_id"]], "objectives")
    assert job.errors[0].reply == "x" * MAX_REPLY_CHARS
    assert job.errors[0].detail == "cut off"


async def test_a_step_retries_a_reply_with_no_usable_json():
    from claude_exam.api.llm.errors import LlmBadReply

    q = question(section=TAGGABLE)
    mongo = FakeMongo([q])
    ica = ScriptedIca(objectives=[LlmBadReply("model returned non-JSON output")])
    job = await run_job(mongo, ica, [q["_id"]], "objectives")
    assert ica.calls == ["objectives", "objectives"]
    assert job.succeeded == 1


async def test_a_job_skips_what_another_job_did_meanwhile():
    """only_missing is checked when the job reaches a question, not when it was queued."""
    q = question(section=TAGGABLE)
    mongo, ica = FakeMongo([q]), ScriptedIca()
    await run_job(mongo, ica, [q["_id"]], "objectives")  # e.g. the import job it waited for
    ica.calls.clear()

    job = await run_job(mongo, ica, [q["_id"]], "objectives", only_missing=True)
    assert ica.calls == []
    assert (job.status, job.succeeded, job.skipped, job.failed) == ("completed", 0, 1, 0)


# --- objectives --------------------------------------------------------------------

TAGGABLE = "Domain 3: Claude Code Configuration & Workflows"


async def tags(mongo, doc):
    return await mongo.get_default_database()["question_objectives"].find_one(
        {"question_id": str(doc["_id"])}
    )


async def test_objectives_job_tags_a_question():
    q = question(section=TAGGABLE)
    mongo, ica = FakeMongo([q]), ScriptedIca()
    job = await run_job(mongo, ica, [q["_id"]], "objectives")
    assert ica.calls == ["objectives"]
    assert (job.mode, job.status, job.succeeded) == ("objectives", "completed", 1)
    record = await tags(mongo, q)
    assert record["objectives"] == ["claude-code-planning"] and record["section"] == TAGGABLE
    assert (record["level"], record["tempting"], record["difficulty"]) == ("apply", [], 1)
    assert record["distractors"][1] is None and record["distractors"][0]["misconception"]
    assert record["input_key"] and record["created_at"] == record["updated_at"]


async def test_objectives_job_skips_current_records_and_redoes_outdated_ones(monkeypatch):
    q = question(section=TAGGABLE)
    mongo, ica = FakeMongo([q]), ScriptedIca()
    await run_job(mongo, ica, [q["_id"]], "objectives")
    first = await tags(mongo, q)

    job = await run_job(mongo, ica, [q["_id"]], "objectives", only_missing=True)
    assert (job.skipped, job.succeeded) == (1, 0) and ica.calls == ["objectives"]

    # The prompt changed since (no version bumped): the record is outdated, tagged again.
    from claude_exam.api.pipeline import objectives

    monkeypatch.setattr(objectives, "_SYSTEM_MESSAGE", objectives._SYSTEM_MESSAGE + "\nNew rule.")
    db = mongo.get_default_database()
    job = await run_job(mongo, ica, [q["_id"]], "objectives", only_missing=True)
    assert (job.skipped, job.succeeded) == (0, 1) and ica.calls == ["objectives"] * 2
    again = await tags(mongo, q)
    assert again["input_key"] != first["input_key"] and again["created_at"] == first["created_at"]
    assert len(db["question_objectives"].docs) == 1


async def test_objectives_job_retries_a_rejected_reply_but_not_a_missing_catalog():
    good, other = question(section=TAGGABLE), question(section="Not in the catalog")
    bad = reply({**objectives_reply(), "primary": "not-in-the-catalog"})
    mongo, ica = FakeMongo([good, other]), ScriptedIca(objectives=[bad])
    job = await run_job(mongo, ica, [good["_id"], other["_id"]], "objectives")
    assert ica.calls == ["objectives", "objectives"]  # rejected, then accepted; none for `other`
    assert (job.status, job.succeeded, job.failed) == ("completed", 1, 1)
    assert (job.errors[0].stage, job.errors[0].status_code) == ("objectives", 422)
    assert await tags(mongo, other) is None


def test_objectives_backfill_and_single_question_route():
    a, b = question(section=TAGGABLE), question(section="Other")
    mongo, ica = FakeMongo([a, b]), ScriptedIca()
    client = client_for(mongo, ica)

    one = client.post("/examination/objectives/backfill", params={"section": TAGGABLE, "limit": 5})
    assert one.status_code == 202 and one.json()["total"] == 1
    job = client.get(f"/examination/jobs/{one.json()['job_id']}").json()
    assert (job["mode"], job["only_missing"], job["succeeded"]) == ("objectives", True, 1)

    # Only the untagged question is left; its section has no objectives yet.
    rest = client.post("/examination/objectives/backfill")
    assert rest.json()["total"] == 1
    job = client.get(f"/examination/jobs/{rest.json()['job_id']}").json()
    assert (job["status"], job["errors"][0]["status_code"]) == ("failed", 422)
    assert (
        client.post("/examination/objectives/backfill", params={"only_missing": "false", "limit": 1}).json()[
            "total"
        ]
        == 1
    )

    single = client.post(f"/examination/{a['_id']}/objectives")
    assert single.status_code == 200 and single.json()["objectives"] == ["claude-code-planning"]
    assert client.post(f"/examination/{b['_id']}/objectives").status_code == 422
    assert client.post(f"/examination/{ObjectId()}/objectives").status_code == 404


# --- story -------------------------------------------------------------------------


def in_chapter(**kw):
    """A question whose scenario paragraph the "pipeline" chapter claims."""
    q = question(**kw)
    q["prompt"]["question"] = (
        "SCENARIO: You are integrating Claude Code into your Continuous Integration pipeline. "
        "QUESTION: Which mode?"
    )
    return q


def outsider(**kw):
    """A question whose scenario paragraph no chapter claims."""
    q = question(**kw)
    q["prompt"]["question"] = "SCENARIO: You run a bakery. QUESTION: Which mode?"
    return q


async def story_record(mongo, doc):
    return await mongo.get_default_database()["question_story"].find_one({"question_id": str(doc["_id"])})


async def test_story_job_writes_a_record_and_skips_what_is_done(monkeypatch):
    q, plain = in_chapter(), outsider()
    mongo, ica = FakeMongo([q, plain]), ScriptedIca()
    job = await run_job(mongo, ica, [q["_id"], plain["_id"]], "story")
    # The story, then its key-free beat; none for the question of an unknown scenario.
    assert ica.calls == ["story", "beat"]
    assert (job.mode, job.succeeded, job.failed) == ("story", 1, 1)
    assert (job.errors[0].stage, job.errors[0].status_code) == ("story", 422)
    record = await story_record(mongo, q)
    assert (record["scenario"], record["stage"], record["origin"]) == ("pipeline", "build", "ica")
    assert (record["order"], record["text_hash"]) == (STORY_ORDER, text_hash(q))
    assert record["beat"] and record["ica"]["total_tokens"] == 7
    assert record["beat_ica"]["total_tokens"] == 7 and record["beat_input_key"]
    assert await story_record(mongo, plain) is None

    job = await run_job(mongo, ica, [q["_id"]], "story", only_missing=True)
    assert (job.skipped, job.succeeded) == (1, 0) and ica.calls == ["story", "beat"]

    # A changed prompt: redone, unless the record is a hand-written seed one.
    from claude_exam.api.pipeline import story

    db = mongo.get_default_database()
    monkeypatch.setattr(story, "_SYSTEM_MESSAGE", story._SYSTEM_MESSAGE + "\nNew rule.")
    job = await run_job(mongo, ica, [q["_id"]], "story", only_missing=True)
    # The new story clears the beat, written for the old one: it is written again.
    assert (job.skipped, job.succeeded) == (0, 1) and ica.calls == ["story", "beat"] * 2
    monkeypatch.setattr(story, "_SYSTEM_MESSAGE", story._SYSTEM_MESSAGE + "\nAnother rule.")
    await db["question_story"].update_one({"question_id": str(q["_id"])}, {"$set": {"origin": "seed"}})
    job = await run_job(mongo, ica, [q["_id"]], "story", only_missing=True)
    assert job.skipped == 1 and ica.calls == ["story", "beat"] * 2


async def test_story_job_retries_a_rejected_reply():
    q = in_chapter()
    bad = reply({**story_reply(), "stage": "finale"})
    mongo, ica = FakeMongo([q]), ScriptedIca(story=[bad])
    job = await run_job(mongo, ica, [q["_id"]], "story")
    assert ica.calls == ["story", "story", "beat"] and job.succeeded == 1


def test_story_backfill_and_single_question_route():
    a, b = in_chapter(), outsider()
    mongo, ica = FakeMongo([a, b]), ScriptedIca()
    client = client_for(mongo, ica)

    first = client.post("/examination/story/backfill")
    assert first.status_code == 202 and first.json()["total"] == 2
    job = client.get(f"/examination/jobs/{first.json()['job_id']}").json()
    assert (job["mode"], job["succeeded"], job["failed"]) == ("story", 1, 1)
    assert client.post("/examination/story/backfill").json()["total"] == 1  # only `b` is left
    assert (
        client.post("/examination/story/backfill", params={"only_missing": "false", "limit": 1}).json()[
            "total"
        ]
        == 1
    )

    single = client.post(f"/examination/{a['_id']}/story")
    assert single.status_code == 200 and single.json()["stage"] == "build"
    assert client.post(f"/examination/{b['_id']}/story").status_code == 422
    assert client.post(f"/examination/{ObjectId()}/story").status_code == 404


# --- routes ------------------------------------------------------------------------


def client_for(mongo, ica, lock=None):
    db = mongo.get_default_database()
    lock = lock or asyncio.Semaphore(1)
    app.dependency_overrides[get_async_collection] = lambda: db["examination"]
    app.dependency_overrides[get_async_objectives_collection] = lambda: db["question_objectives"]
    app.dependency_overrides[get_async_story_collection] = lambda: db["question_story"]
    app.dependency_overrides[get_async_decomposition_collection] = lambda: db["question_decomposition"]
    app.dependency_overrides[get_async_game_question_collection] = lambda: db["game_question"]
    app.dependency_overrides[get_async_jobs_collection] = lambda: db["simplification_jobs"]
    app.dependency_overrides[get_async_question_findings_collection] = lambda: db["question_findings"]
    app.dependency_overrides[get_async_entity_catalog_collection] = lambda: db["entity_catalog"]
    app.dependency_overrides[get_llm] = lambda: ica
    app.dependency_overrides[get_simplification_lock] = lambda: lock
    return TestClient(app)  # background tasks run before the call returns


def upload(client, item=None, name="architect-x.json", **params):
    item = {k: v for k, v in (item or in_chapter(section=TAGGABLE)).items() if k != "_id"}
    body = json.dumps({"results": [item]}).encode()
    return client.post("/examination/import", params=params, files={"file": (name, body, "application/json")})


def test_an_import_takes_its_kind_from_the_uploader_or_the_file_name():
    mongo, ica = FakeMongo(), ScriptedIca()
    client = client_for(mongo, ica)
    refused = upload(client, name="x.json", dry_run="true")
    assert refused.status_code == 400 and refused.json()["code"] == "invalid_import"
    assert "kind=" in refused.json()["detail"]
    assert upload(client, name="x.json", kind="student", dry_run="true").status_code == 422
    # The same SCENARIO-paragraph item, declared developer, is stored as developer.
    resp = upload(client, name="x.json", kind="developer", simplify="false")
    assert resp.status_code == 200
    assert [k["name"] for k in resp.json()["kinds"]] == ["developer"]
    (stored,) = mongo.get_default_database()["examination"].docs
    assert stored["kind"] == "developer"


@pytest.mark.parametrize(
    ("params", "calls"),
    [
        (
            {},
            [
                "objectives",
                "story",
                "decompose",
                "background",
                "analogy",
                "frame",
                "beat",
                "flow",
                "option_flows",
                "resolve",
                "playout",
                "highlights",
            ],
        ),
        ({"simplify": "false"}, []),
    ],
)
def test_import_runs_the_whole_pipeline_unless_disabled(params, calls):
    mongo, ica = FakeMongo(), ScriptedIca()
    client = client_for(mongo, ica)
    resp = upload(client, **params)
    assert resp.status_code == 200 and resp.json()["inserted"] == 1
    if calls:
        job = client.get(f"/examination/jobs/{resp.json()['job_id']}").json()
        assert (job["mode"], job["status"], job["succeeded"]) == ("full", "completed", 1)
    else:
        assert resp.json()["job_id"] is None
    assert ica.calls == calls


def test_a_manual_import_holds_the_questions_and_starts_no_job():
    mongo, ica = FakeMongo(), ScriptedIca()
    client = client_for(mongo, ica)
    # manual wins over simplify
    resp = upload(client, manual="true", simplify="true")
    assert resp.status_code == 200
    assert (resp.json()["inserted"], resp.json()["job_id"], resp.json()["manual"]) == (1, None, True)
    assert mongo.get_default_database()["examination"].docs[0]["pipeline_mode"] == "manual"
    assert ica.calls == []
    # An ordinary import stores nothing extra.
    other = upload(
        client,
        in_chapter(section=TAGGABLE, prompt={"question": "Other?", "answers": ["a", "b"]}),
        simplify="false",
    )
    assert other.json()["manual"] is False
    assert "pipeline_mode" not in mongo.get_default_database()["examination"].docs[1]


def test_backfills_skip_held_questions_unless_asked():
    held = in_chapter(section=TAGGABLE, pipeline_mode="manual")
    mongo, ica = FakeMongo([held]), ScriptedIca()
    client = client_for(mongo, ica)
    for route in ("pipeline", "objectives", "story"):
        assert client.post(f"/examination/{route}/backfill").json()["total"] == 0, route
    assert ica.calls == []
    resp = client.post("/examination/pipeline/backfill", params={"include_manual": "true"})
    assert resp.json()["total"] == 1
    # The full job left no required step missing, so the question was released.
    assert "pipeline_mode" not in mongo.get_default_database()["examination"].docs[0]


def test_a_held_question_stays_held_while_a_required_step_is_missing():
    held = in_chapter(section=TAGGABLE, pipeline_mode="manual")
    ica = ScriptedIca(decompose=[ApiError("x")])
    mongo = FakeMongo([held])
    client = client_for(mongo, ica)
    client.post("/examination/pipeline/backfill", params={"include_manual": "true"})
    assert mongo.get_default_database()["examination"].docs[0]["pipeline_mode"] == "manual"


def test_a_held_question_waits_for_its_resolution():
    # Without a resolution there is no game document, so releasing it would serve nothing.
    held = in_chapter(section=TAGGABLE, pipeline_mode="manual")
    ica = ScriptedIca(resolve=[ApiError("x")])
    mongo = FakeMongo([held])
    client = client_for(mongo, ica)
    client.post("/examination/pipeline/backfill", params={"include_manual": "true"})
    db = mongo.get_default_database()
    assert db["examination"].docs[0]["pipeline_mode"] == "manual"
    assert db["game_question"].docs == []


def test_a_held_question_is_released_once_composed():
    held = in_chapter(section=TAGGABLE, pipeline_mode="manual")
    mongo, ica = FakeMongo([held]), ScriptedIca()
    client = client_for(mongo, ica)
    client.post("/examination/pipeline/backfill", params={"include_manual": "true"})
    db = mongo.get_default_database()
    assert "pipeline_mode" not in db["examination"].docs[0]
    # Composed while held, then released: the game document follows the hold.
    assert [d["held"] for d in db["game_question"].docs] == [False]


# --- stored shapes ----------------------------------------------------------------------


def test_malformed_stored_entities_read_as_none():
    from claude_exam.api.pipeline.entities import stored_entities

    for bad in ({"entities": [{"name": "no id"}]}, {"entities": [], "answers": "x"}, {"question": 5}):
        assert stored_entities({"entities": bad}) == PromptEntities()
    with pytest.raises(ValueError):
        PromptEntities.model_validate({"entities": [{"name": "no id"}]})


# --- real MongoDB --------------------------------------------------------------------


@pytest.mark.skipif(not MONGO_URL, reason="set TEST_MONGO_URL to run against MongoDB")
async def test_pipeline_against_mongodb():
    """The decomposition, then the flow job updates its record in place; the conditional
    write matches the `updated_at` Mongo read back (stored to the millisecond)."""
    name = f"claude_exam_test_{secrets.token_hex(6)}"
    mongo = AsyncMongoClient(MONGO_URL, serverSelectionTimeoutMS=3000)
    try:
        db = mongo[name]
        q = question()
        await db["examination"].insert_one(q)
        ica = ScriptedIca(
            decompose=[reply(decomposition_with_plan_mode())],
            flow=[ApiError("x")],
        )

        async def job(mode, only_missing=False):
            done = await fakes.run_job(db, ica, [q["_id"]], mode, only_missing, model=MODEL)
            return done.model_dump()

        assert (await job("decompose"))["stages_failed"] == {"flow": 1}
        before = await db["question_decomposition"].find_one({"question_id": str(q["_id"])})
        assert (await job("flow", True))["succeeded"] == 1
        after = await db["question_decomposition"].find_one({"question_id": str(q["_id"])})
        assert after["flow"] and after["resolution"]
        assert (after["semantic"], after["parts"], after["created_at"]) == (
            before["semantic"],
            before["parts"],
            before["created_at"],
        )
        assert (await job("flow", True))["skipped"] == 1
        assert DecompositionRecord(**after).flow_ica is not None
    finally:
        await mongo.drop_database(name)
        await mongo.close()


async def test_beat_and_story_send_their_reply_schema_and_keep_their_input_keys():
    from claude_exam.api.pipeline import beat, story

    q = question(section=TAGGABLE)
    mongo, ica = FakeMongo([q]), ScriptedIca()
    await run_job(mongo, ica, [q["_id"]], "story")
    assert ica.formats.count("json_schema") >= 2  # the story and the beat
    # The schema is flat (no $defs) and not part of the input key: the key is the hash of
    # the messages alone, so a record written before the schema existed stays current.
    from claude_exam.api.llm.providers.ica.service import strict_schema
    from claude_exam.api.pipeline.step_key import step_key

    assert "$defs" not in strict_schema(story.StoryReply)
    assert story.input_key(q) == step_key(story.CODE_VERSION, *story.messages(q))
    names = {m.__name__ for m in (story.StoryReply, story.StoryPickReply, beat.BeatReply)}
    assert names == {"StoryReply", "StoryPickReply", "BeatReply"}
    assert set(story.StoryReply.model_json_schema()["properties"]) == {"stage", "win", "fail"}
    assert "scenario" in story.StoryPickReply.model_json_schema()["properties"]


# --- logging ----------------------------------------------------------------------


def _records(caplog, text):
    return [r for r in caplog.records if text in r.getMessage()]


async def test_a_failed_step_is_logged_with_its_job_question_stage_and_code(caplog):
    from claude_exam.api import logging_config

    caplog.set_level("INFO", logger="claude_exam")
    caplog.handler.addFilter(logging_config.ContextFilter())  # what configure_logging adds
    q = question(section=TAGGABLE)
    ica = ScriptedIca(objectives=[ApiError("bad key")])
    job = await run_job(FakeMongo([q]), ica, [q["_id"]], "objectives")
    (failure,) = _records(caplog, "step objectives failed")
    assert failure.job_id == job.id
    assert failure.question_id == str(q["_id"])
    assert failure.stage == "objectives"
    assert "bad key" in failure.getMessage()
    assert "bad_request" in failure.getMessage()
    assert _records(caplog, f"job {job.id} finished: status=failed")


async def test_a_retry_is_logged_with_its_attempt_and_delay(caplog):
    caplog.set_level("INFO", logger="claude_exam")
    q = question(section=TAGGABLE)
    ica = ScriptedIca(objectives=[LlmRateLimited("slow down")])
    await run_job(FakeMongo([q]), ica, [q["_id"]], "objectives")
    (retry,) = _records(caplog, "retrying after")
    assert "try 1 of 4" in retry.getMessage()
    assert "status 429" in retry.getMessage()
    assert _records(caplog, "step objectives stored")


async def test_a_cut_off_reply_is_logged_with_its_finish_reason_and_limit(caplog):
    caplog.set_level("INFO", logger="claude_exam")
    q = question(section=TAGGABLE)
    cut = {"choices": [{"message": {"content": '{"a"'}, "finish_reason": "length"}], "usage": {}}
    await run_job(FakeMongo([q]), ScriptedIca(objectives=[cut]), [q["_id"]], "objectives")
    (line,) = _records(caplog, "reply stopped early")
    assert "finish_reason='length'" in line.getMessage()
    assert "max_tokens=16000" in line.getMessage()


async def test_a_reply_a_parser_rejects_is_kept_on_the_jobs_error(caplog):
    q = question(section=TAGGABLE)
    bad = reply({**objectives_reply(), "primary": "no-such-objective"})
    job = await run_job(
        FakeMongo([q]), ScriptedIca(objectives=[bad, bad, bad, bad]), [q["_id"]], "objectives"
    )
    assert job.failed == 1
    assert "no-such-objective" in job.errors[0].reply
    assert _records(caplog, "rejected by its parser")


def test_logging_config_binds_fields_and_formats_json():
    import io
    import sys

    from claude_exam.api import logging_config as lc

    buffer = io.StringIO()
    real = sys.stdout
    sys.stdout = buffer
    try:
        lc.configure_logging("INFO", "json")
        with lc.bind(job_id="j1", question_id="q1", stage="story"):
            logging.getLogger("claude_exam.test").info("hello")
        logging.getLogger("claude_exam.test").info("outside")
    finally:
        sys.stdout = real
        logger = logging.getLogger("claude_exam")
        logger.handlers.clear()
        logger.propagate = True
    first, second = (json.loads(line) for line in buffer.getvalue().splitlines())
    assert (first["job_id"], first["question_id"], first["stage"]) == ("j1", "q1", "story")
    assert "job_id" not in second
    assert lc.clip("x" * 600, 10).startswith("xxxxxxxxxx...")
