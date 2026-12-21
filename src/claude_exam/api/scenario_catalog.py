"""The game's main scenario: one company, one chapter per exam scenario, as a closed,
hand-approved list.

Most source questions start with `SCENARIO: <paragraph> QUESTION: <stem>`, and the
paragraph is one of a few that repeat word for word. A chapter (`ScenarioDef`) claims a
paragraph by its `marker`, so the chapter of such a question is read from its text and
needs no model call. A question without a paragraph has no chapter of its own: the story
step lets the model pick one of the chapters for it. Inside a chapter every question
belongs to one stage of `STAGES`, the same list for all chapters; that part is decided
per question (`story.py`, or the seed file `data/story_seed.json`).

Edit this file by hand and review the change. A paragraph no chapter claims leaves its
questions without a chapter; the import's dry run and `scripts/propose_scenarios.py`
list them.

A chapter's intro and people are in the prompts written from it, so changing them
outdates (by input key, `step_key.py`) only that chapter's questions; adding a chapter
costs nothing for the others. Titles, districts and outros can change freely.

The casts are empty for now (no named people until the characters are designed): the
prompts then tell the model to name no person. Giving a chapter a cast puts its names
back into the story, beat and resolution prompts and outdates that chapter's records.

**Structure and skin.** A chapter's structure (`ChapterDef`: its key, the marker that
claims a paragraph or the capability-map domains that place questions, its cast) is kept
apart from its themed text (`SKIN`: title, district, intro, outro, with `COMPANY` and
`COMPANY_INTRO`), so the company can be reskinned by replacing the text alone. Keys are
theme-neutral and never change (story records and round filters name them). A reskin
outdates the story records that read the changed intros (a story backfill).

**Chapters placed by domain.** A kind whose questions share no paragraph (`kinds.py`:
developer questions) gets its chapter from the vault's curation instead: the question's
first problem hub (vault order), the capability-map domain that hub sits under (the first
capability listing it, as the game places it) and the chapter whose `domains` include
that domain (`domain_chapter`). Such chapters have no marker; the model picks one
only for a question in no hub (`frame.chapter_pick`, shown by its domains' titles). Their groups and drafts come from `scripts/propose_dev_chapters.py`
(`docs/narrative_knowledge_graph_report.md`).
"""

import hashlib
import re
from typing import NamedTuple

from claude_exam.api.kinds import has_chapters
from claude_exam.api.text import squash


class ScenarioDef(NamedTuple):
    key: str
    title: str
    # The place on the game's map.
    district: str
    # Shown once when the player enters the chapter; replaces the source's paragraph.
    intro: str
    # Shown when the chapter is finished.
    outro: str
    # Lower-case words found in the source's scenario paragraph, and in no other.
    marker: str
    # The people of the chapter, as (name, role). The model uses these names and no
    # others, so every question of a chapter is brought by the same few people. Empty
    # for now: the prompts then name no person.
    cast: tuple[tuple[str, str], ...] = ()
    # Capability-map domain keys whose questions this chapter holds (a chapter placed by
    # domain, with no marker); () for a chapter that claims a paragraph.
    domains: tuple[str, ...] = ()


class ChapterDef(NamedTuple):
    """A chapter's structure, which no reskin changes."""

    key: str
    marker: str = ""
    domains: tuple[str, ...] = ()
    cast: tuple[tuple[str, str], ...] = ()


class ChapterText(NamedTuple):
    """A chapter's themed text (the skin)."""

    title: str
    district: str
    intro: str
    outro: str


class StageDef(NamedTuple):
    key: str
    title: str
    # What the model reads when it picks a stage.
    description: str


COMPANY = "Copperline"
COMPANY_INTRO = (
    "Copperline sells home goods online and runs on a billing system older than most of "
    "its engineers. You are its first Claude architect. Its teams are waiting for you, "
    "each with a system to build on Claude, and each will bring you its decisions and "
    "its incidents."
)

# The structure, in play order: first the chapters that claim a scenario paragraph
# (architect questions), then those placed by capability-map domain (developer
# questions), ordered by the domains' prerequisite tiers.
CHAPTERS: tuple[ChapterDef, ...] = (
    ChapterDef("dev-tools", marker="developer productivity tools"),
    ChapterDef("support", marker="customer support resolution agent"),
    ChapterDef("pipeline", marker="continuous integration"),
    ChapterDef("research", marker="multi-agent research system"),
    ChapterDef("workflow", marker="accelerate software development"),
    ChapterDef("extraction", marker="structured data extraction"),
    ChapterDef("dev-api", domains=("api", "cost")),
    ChapterDef("dev-release", domains=("eval", "output", "prompts")),
    ChapterDef("dev-agents", domains=("agents", "context", "tools")),
    ChapterDef("dev-guardrails", domains=("hooks", "security", "mcp")),
    ChapterDef("dev-setup", domains=("cc", "ci")),
)

# The skin: each chapter's themed text, by key.
SKIN: dict[str, ChapterText] = {
    "dev-tools": ChapterText(
        "Know the Legacy", "The Archive",
        "The platform team wants an agent that helps engineers explore the legacy billing "
        "code, generate boilerplate and automate chores, using the built-in tools and MCP "
        "servers. Nobody fully understands that code any more. Start here.",
        "Engineers now ask the agent before they ask each other, and the billing code "
        "has a map.",
    ),
    "support": ChapterText(
        "The Front Desk", "Front Desk",
        "The support team wants an agent that resolves returns, billing disputes and "
        "account issues on first contact, using get_customer, lookup_order, "
        "process_refund and escalate_to_human, and that hands over to a person when it "
        "should. The target is 80% resolved at first contact.",
        "The agent closes most cases alone, and the people behind it get cases they can "
        "act on.",
    ),
    "pipeline": ChapterText(
        "Guard the Pipeline", "The Pipeline",
        "The delivery team wants Claude Code in CI/CD: reviewing pull requests, "
        "generating tests and commenting where it matters, without burying developers in "
        "false positives.",
        "Reviews arrive before the coffee does, and developers read them.",
    ),
    "research": ChapterText(
        "The Research Desk", "Research Desk",
        "The strategy team wants a research system: a coordinator that delegates to "
        "subagents for web search, document analysis, synthesis and report writing, and "
        "produces reports whose every claim has a source.",
        "Leadership reads the reports and, more to the point, trusts the citations.",
    ),
    "workflow": ChapterText(
        "Set Up the Workbench", "The Workshop",
        "The application team wants Claude Code in its daily work: writing and "
        "refactoring code, debugging and documentation, with shared slash commands, "
        "CLAUDE.md files and a clear sense of when to plan first and when to just do it.",
        "A new engineer gets the team's conventions with the first pull, and big changes "
        "start with a plan.",
    ),
    "extraction": ChapterText(
        "Read the Paperwork", "The Records Room",
        "The finance team wants a system that pulls invoices, contracts and forms into "
        "structured records, checks every record against a JSON schema, and hands clean "
        "data to the billing system without hand fixes.",
        "Invoices file themselves, and the records that reach billing are ones nobody has "
        "to check twice.",
    ),
    "dev-api": ChapterText(
        "Run the Engine Room", "The Engine Room",
        "The web team wants one shared service that calls Claude directly from "
        "Copperline's applications: a live shopping assistant, large overnight catalogue "
        "jobs and a move to newer models. Replies must feel quick, failures must be "
        "traceable, and finance wants a bill that stops surprising it.",
        "The shopping assistant answers fast, the overnight jobs cost less, and when a "
        "request fails, the team can find it and say why.",
    ),
    "dev-release": ChapterText(
        "Prove It Before Launch", "The Test Bench",
        "The quality team wants a release process for everything Copperline builds on "
        "Claude: prompts, evaluations, and services whose output other systems read. "
        "Teams keep asking whether their work is ready to ship, and so far the answer has "
        "been that it looked fine.",
        "Teams ship with evidence in hand and a way back ready, and the code downstream "
        "reads what Claude sends.",
    ),
    "dev-agents": ChapterText(
        "Mind the Back Office", "The Warehouse",
        "The operations team wants an agent that works through long jobs on its own: "
        "reconciling orders against stock, chasing carriers, preparing forecasts and "
        "reports. It uses tools into inventory, shipping and billing, and subagents for "
        "the heavy reading. Some jobs run for hours, and some are picked up days later.",
        "Long jobs finish, resume and hand over without losing their thread, and the "
        "agent reaches only for what the job needs.",
    ),
    "dev-guardrails": ChapterText(
        "Fit the Locks", "The Vault",
        "The security and integrations team wants a shared layer that connects Claude "
        "agents to Copperline's payments, orders and customer data, one that many teams "
        "can reuse. Card numbers, refunds and customer records all pass through it, and "
        "the auditors are already asking questions.",
        "Agents reach only what they need, the rules hold on every call, and nobody "
        "relies on a prompt to keep a secret.",
    ),
    "dev-setup": ChapterText(
        "Write the House Rules", "The Rulebook",
        "The developer experience team wants Claude Code configured the same way across "
        "twenty teams: shared conventions, skills for repeat chores, room for personal "
        "preferences, and unattended runs in CI. Every team has its own habits, and none "
        "of them agree.",
        "Every team starts from the same setup, personal tweaks stay personal, and the "
        "unattended runs finish without anyone watching.",
    ),
}

SCENARIOS: tuple[ScenarioDef, ...] = tuple(
    ScenarioDef(c.key, *SKIN[c.key], c.marker, c.cast, c.domains)
    for c in CHAPTERS
)
# Chapters a paragraph claims (and the model may pick for a question without one).
PARAGRAPH_SCENARIOS: tuple[ScenarioDef, ...] = tuple(s for s in SCENARIOS if s.marker)
# Chapters placed by domain.
DOMAIN_SCENARIOS: tuple[ScenarioDef, ...] = tuple(s for s in SCENARIOS if s.domains)

STAGES: tuple[StageDef, ...] = (
    StageDef(
        "design", "Design",
        "choosing the architecture or approach before or while building: how agents, "
        "loops, sessions, subagents or passes are arranged",
    ),
    StageDef(
        "build", "Build",
        "making one part work well: a tool, its description, a prompt, examples, a "
        "schema, a hook",
    ),
    StageDef(
        "team", "Team",
        "sharing the work with the team or the pipeline: repository configuration, "
        "CLAUDE.md, rules, skills, MCP server scopes, CI settings",
    ),
    StageDef(
        "incident", "Incident",
        "something already running fails: production logs, traces, audits or reports "
        "from users show a wrong or unreliable result",
    ),
    StageDef(
        "scale", "Scale",
        "growth or cost: more volume, more tools, longer sessions, larger inputs, "
        "batch work, or less human review",
    ),
)

KEY_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
BY_KEY: dict[str, ScenarioDef] = {s.key: s for s in SCENARIOS}
STAGE_KEYS: tuple[str, ...] = tuple(s.key for s in STAGES)

assert len(BY_KEY) == len(SCENARIOS), "scenario keys must be unique"
assert all(KEY_PATTERN.match(k) for k in (*BY_KEY, *STAGE_KEYS)), "keys are kebab-case"
assert set(SKIN) == set(BY_KEY), "every chapter has its text in SKIN, and only chapters do"
assert all(bool(s.marker) != bool(s.domains) for s in SCENARIOS), (
    "a chapter claims a paragraph (marker) or holds domains, never both or neither"
)
_DOMAIN_OWNER: dict[str, str] = {d: s.key for s in DOMAIN_SCENARIOS for d in s.domains}
assert len(_DOMAIN_OWNER) == sum(len(s.domains) for s in DOMAIN_SCENARIOS), (
    "a domain belongs to one chapter"
)

_SPLIT = re.compile(r"^\s*SCENARIO:\s*(.*?)\s*QUESTION:\s*(.*?)\s*$", re.DOTALL)


def _squash(text: str) -> str:
    """What a marker is looked for in, and what `text_hash` hashes: keep it as it is
    (every stored hash depends on it)."""
    return squash(text).lower()


def split_scenario(question: object) -> tuple[str, str]:
    """The scenario paragraph and the question itself. A text without the source's
    `SCENARIO:` / `QUESTION:` markers has no paragraph: ("", the text)."""
    text = question if isinstance(question, str) else ""
    found = _SPLIT.match(text)
    return (found.group(1), found.group(2)) if found else ("", text.strip())


def scenario_of(doc: dict) -> ScenarioDef | None:
    """The chapter an `examination` question belongs to, or None when its scenario
    paragraph is missing or no chapter claims it, or its kind has no chapters
    (`kinds.py`)."""
    if not has_chapters(doc):
        return None
    paragraph = _squash(split_scenario((doc.get("prompt") or {}).get("question"))[0])
    if not paragraph:
        return None
    return next((s for s in PARAGRAPH_SCENARIOS if s.marker in paragraph), None)


def unknown_paragraph(doc: dict) -> str:
    """The question's scenario paragraph when no chapter claims it, else "". Such a
    question needs a new chapter in this file before it can get a story. A kind without
    chapters has none to claim it."""
    if not has_chapters(doc):
        return ""
    paragraph = split_scenario((doc.get("prompt") or {}).get("question"))[0]
    return paragraph if paragraph and scenario_of(doc) is None else ""


def stem_of(doc: dict) -> str:
    """The question without its scenario paragraph; "" when it has no known chapter (the
    paragraph is then the only context the player gets, so it must stay). A kind without
    chapters (`kinds.py`: a developer question) is all stem: the whole question."""
    if not has_chapters(doc):
        return split_scenario((doc.get("prompt") or {}).get("question"))[1]
    if scenario_of(doc) is None:
        return ""
    return split_scenario((doc.get("prompt") or {}).get("question"))[1]


def text_hash(doc: dict) -> str:
    """Identifies a question by its text and answers, so the story seed still finds it
    after the bank is imported again under new ids."""
    prompt = doc.get("prompt") or {}
    parts = [prompt.get("question") or "", *(a or "" for a in prompt.get("answers") or [])]
    return hashlib.sha1("\n".join(_squash(p) for p in parts).encode()).hexdigest()[:16]


def known_scenario(key: object) -> str | None:
    return key if isinstance(key, str) and key in BY_KEY else None


def domain_of(problem_key: str, capability_map: dict | None) -> str:
    """The capability-map domain a problem hub sits under: the first capability (domains
    in map order) that lists it, as the game places it; "" when none does."""
    domains = sorted((capability_map or {}).get("domains") or [], key=lambda d: d.get("order", 0))
    for domain in domains:
        for capability in domain.get("capabilities") or []:
            if problem_key in (capability.get("problem_keys") or []):
                return domain.get("key") or ""
    return ""


def domain_chapter(problems: list | None, capability_map: dict | None) -> str:
    """The chapter placed by domain of a question in `problems` (its hubs, in vault
    order): the first hub whose domain a chapter holds decides; "" when none does."""
    for problem in problems or []:
        chapter = _DOMAIN_OWNER.get(domain_of(problem.get("key") or "", capability_map))
        if chapter:
            return chapter
    return ""


def known_stage(key: object) -> str | None:
    return key if isinstance(key, str) and key in STAGE_KEYS else None
