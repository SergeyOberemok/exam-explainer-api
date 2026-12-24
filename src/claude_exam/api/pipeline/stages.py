"""The steps each job mode runs, and which of them a question still needs.

A step is done when its stored result is current (`keys.is_current`: written from the
messages the step would send today). The job (`batch`), the backfills (`service.py`) and
the hold (`hold_service.py`) all decide from here.
"""

from claude_exam.api.pipeline import keys as pipeline_keys
from claude_exam.api.pipeline import switches
from claude_exam.api.pipeline.records import Records
from claude_exam.api.pipeline.schemas.jobs import JobMode, JobStage
from claude_exam.api.pipeline.stores import Stores

# The steps each job mode runs for a question, in order. In "full": the objectives, whose
# difficulty orders a new story record; the decomposition, then what is built on it: the
# visual entities (in code), the background (how the components it names work) with its
# check against the explanation, the analogy that mirrors it and its payoff (with the
# key), and the briefing that shows them (in code); the frame, whose leak gate reads the
# decomposition; the flow and the steps of each answer; last the game document, composed
# in code from all of them.
STAGES: dict[JobMode, tuple[JobStage, ...]] = {
    "full": (
        "objectives",
        "decompose",
        "entities",
        "background",
        "background_check",
        "analogy",
        "analogy_payoff",
        "briefing",
        "frame",
        "flow",
        "option_flows",
        "compose",
    ),
    "compose": ("compose",),
    "decompose": (
        "decompose",
        "entities",
        "background",
        "background_check",
        "analogy",
        "analogy_payoff",
        "briefing",
        "frame",
        "flow",
        "option_flows",
    ),
    "flow": ("flow",),
    # Unlike the other step modes this one composes (no model call), so a backfill of
    # play-outs reaches the game without asking any upstream step again.
    # The same for the answer steps: drawn from the stored decomposition, then composed.
    "option_flows": ("option_flows", "compose"),
    # And for the briefing (no model call at all): rebuilt, then composed.
    "briefing": ("briefing", "compose"),
    # The same for the visual entities (no model call).
    "entities": ("entities", "compose"),
    # The background (key-free, from the stored decomposition) goes into the briefing,
    # so both are written again, then composed.
    # The analogy reads the background, so it is written again too.
    "background": (
        "background",
        "background_check",
        "analogy",
        "analogy_payoff",
        "briefing",
        "compose",
    ),
    # The check of the stored background (sees the key, only drops facts): the analogy
    # and the briefing read the checked facts, so they follow when a fact was dropped.
    "background_check": ("background_check", "analogy", "analogy_payoff", "briefing", "compose"),
    # The analogy (key-free) goes into the briefing and its payoff (with the key) into
    # the game document's key; then both are composed. The background stays as stored.
    "analogy": ("analogy", "analogy_payoff", "briefing", "compose"),
    "objectives": ("objectives",),
    # The inputs and outputs of a question (`case.py`). A mode of its own, not in "full"
    # while the question links are a pilot (2026-12-22). The game shows its cause and
    # results only through the explainer, which a changed case outdates, so the explainer
    # mode composes and this one does not (it also runs on questions not decomposed yet).
    "case": ("case",),
    # The question in simple words (`explainer.py`), from its case, then the game document,
    # whose key holds it. Not in "full": only the developer questions have one.
    "explainer": ("explainer", "compose"),
    # The frame (key-free: the beat and the place in the story, `frame.py`), then the
    # game document. It replaces the story and beat steps, switched off since 2026-12-20.
    "frame": ("frame", "compose"),
}


def stages_of(mode: JobMode) -> tuple[JobStage, ...]:
    """The steps a job of `mode` runs today: `STAGES[mode]` without the steps switched
    off (`switches.DISABLED`, from `PIPELINE_DISABLED_STEPS`)."""
    return switches.enabled(STAGES[mode])


async def load_records(stores: Stores, doc: dict) -> Records:
    """The question's stored records, as `pipeline_keys` reads them."""
    return await stores.records.load(str(doc["_id"]))


async def is_current(stage: JobStage, stores: Stores, doc: dict) -> bool:
    """Whether the question already has what `stage` would store, written from today's
    inputs (`pipeline_keys.is_current`; a seed story record counts as current). A job
    with `only_missing` skips such a step, which is what makes running it again cheap."""
    return pipeline_keys.is_current(stage, doc, await load_records(stores, doc))


async def missing_stages(mode: JobMode, stores: Stores, doc: dict) -> list[JobStage]:
    """The steps of `mode` a question still needs (its records are read once); a step
    switched off (`switches.DISABLED`) is never needed."""
    records = await load_records(stores, doc)
    return [s for s in stages_of(mode) if not pipeline_keys.is_current(s, doc, records)]
