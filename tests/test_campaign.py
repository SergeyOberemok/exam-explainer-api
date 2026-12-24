"""The main path of a section and the gate of its campaign (`knowledge/campaign.py`)."""

import argparse
import asyncio
import copy
import dataclasses
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.knowledge import campaign as cp
from test_question_links import edge, question


def path_of(links, acts=("x", "y"), **difficulty):
    qs = [question(i, hubs=("x",), difficulty=difficulty.get(i, 1)) for i in "abc"]
    qs += [question(i, hubs=("y",), difficulty=difficulty.get(i, 1)) for i in "de"]
    return cp.main_path(qs, links, acts)


def test_the_path_follows_links_inside_an_act_and_keeps_acts_whole():
    path = path_of([edge("c", "a"), edge("a", "b", "DEEPENS"), edge("b", "e")])
    assert path.acts == [("x", ["c", "a", "b"]), ("y", ["e", "d"])]
    assert [e and e["type"] for *_, e in path.steps] == ["LEADS_TO", "DEEPENS", "LEADS_TO", None]
    assert path.backwards == []


def test_without_links_the_easier_comes_first_and_a_repair_joins_nothing():
    path = path_of([edge("c", "a", "REPAIRS") | {"answer": 0}], a=3, b=2, c=1)
    assert path.acts[0][1] == ["c", "b", "a"]
    assert not any(e for *_, e in path.steps)
    assert all(e is None for *_, e in path_of([edge("a", "b", "REPAIRS")]).steps)


def test_a_loop_of_links_still_gives_a_path():
    path = path_of([edge("a", "b"), edge("b", "c"), edge("c", "a")])
    assert sorted(path.acts[0][1]) == ["a", "b", "c"] and len(path.backwards) == 1


def test_the_best_act_order_runs_with_the_links():
    act = {"a": "x", "b": "y", "c": "y"}
    links = [edge("b", "a"), edge("c", "a", "DEEPENS"), edge("a", "c", "CONTRASTS_WITH"), edge("b", "c")]
    assert cp.act_orders(links, act, ["x", "y"]) == [(2, ("y", "x")), (-2, ("x", "y"))]


def test_many_acts_get_the_best_order_without_trying_every_one():
    acts = list("hgfedcba")
    act = {i: i for i in acts}
    links = [edge(a, b) for a, b in zip("abcdefgh", "bcdefgh")]
    (value, order), *others = cp.act_orders(links, act, acts)
    assert (value, "".join(order)) == (7, "abcdefgh")
    assert others and all(v <= 7 and sorted(o) == sorted(acts) for v, o in others)
    # Without links between them the acts stay as given.
    assert cp.act_orders([], {}, acts)[0] == (0, tuple(acts))


def test_an_act_comes_after_the_one_it_needs_whatever_the_links_say(monkeypatch):
    act = {i: i for i in "abc"}
    links = [edge("a", "b"), edge("a", "c"), edge("b", "c")]
    needs = {("c", "a")}  # a needs c first
    assert cp.act_orders(links, act, list("abc"))[0] == (3, ("a", "b", "c"))
    value, order = cp.act_orders(links, act, list("abc"), needs)[0]
    assert value == -1 and cp.broken_needs(order, needs) == []
    # Needs that contradict each other: the fewest broken, then the links.
    both = {("c", "a"), ("a", "c")}
    assert cp.act_orders(links, act, list("abc"), both)[0] == (3, ("a", "b", "c"))
    # More acts than are all tried: as good as the best of all.
    monkeypatch.setattr(cp, "MAX_ACTS", 2)
    found = cp.act_orders(links, act, list("abc"), needs)[0]
    assert found[0] == -1 and cp.broken_needs(found[1], needs) == []


def test_the_order_of_many_acts_is_as_good_as_the_best_of_all(monkeypatch):
    acts = list("uvwxyz")
    act = {i: i for i in acts}
    links = [edge(a, b) for a, b in ("zu", "uz", "zv", "yw", "wx", "xy", "vu", "yu", "zx")]
    best = cp.act_orders(links, act, acts)[0]
    monkeypatch.setattr(cp, "MAX_ACTS", 3)
    assert cp.act_orders(links, act, acts)[0] == best


WORDS = "The team opens the invoice and cannot say which of its jobs made it grow this month or why it did"
DRAFT = {
    "title": "The Quiet Bill",
    "goal": "Finance gets a bill it can expect every month",
    "opening": f"{WORDS}. Other teams have been here before.",
    "meter": {"name": "The bill", "levels": ["steady", "calm", "uneasy", "rising", "out of hand"]},
    "acts": [
        {"title": "Read the bill", "intro": f"{WORDS}.", "outro": f"{WORDS}."},
        {
            "title": "Cut the waste",
            "intro": f"{WORDS}.",
            "outro": "Now set cache_control where it pays, and the invoice stays where finance expects it.",
        },
    ],
    "bridges": ["The team can read its invoice now, and one part of it is far too large."],
    "endings": dict.fromkeys(("good", "mixed", "bad"), f"{WORDS}."),
}
ACTS = [[question("a")], [question("b")]]


def errors(change=lambda d: None):
    draft = copy.deepcopy(DRAFT)
    change(draft)
    return "\n".join(cp.reply_errors(draft, ACTS))


def test_a_good_draft_passes_and_the_last_outro_may_name_what_was_learned():
    assert errors() == ""


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda d: d["acts"].pop(), "exactly 2 are needed"),
        (lambda d: d["bridges"].append("x"), "bridges, exactly 1"),
        (lambda d: d["meter"]["levels"].pop(), "exactly 5 different levels"),
        (lambda d: d.update(goal="A small bill"), "goal has 3 words"),
        (lambda d: d["endings"].update(good=f"{WORDS} by 40 dollars."), "good ending has a number"),
        (
            lambda d: d["acts"][1].update(intro=f"{WORDS}, so it tries cache_control."),
            "act 2 intro gives away",
        ),
        # The first act's outro is read before the second act's questions.
        (
            lambda d: d["acts"][0].update(outro=f"{WORDS}, so it tries cache_control."),
            "act 1 outro gives away",
        ),
    ],
)
def test_the_gate_names_what_is_wrong(change, expected):
    assert expected in errors(change)


def test_the_prompt_is_complete():
    system, user = cp.messages(
        "Copperline",
        {"title": "T", "intro": "I", "outro": "O"},
        "a calm bill",
        "the bill",
        [{"problem": "P", "count": 1, "symptoms": ["seen"], "learned": ["known"]}] * 2,
        schema_skeleton(cp.CampaignReply),
    )
    assert "{{" not in system and "(1 in all)" in system
    assert "ACT 2: P (1 questions)" in user and user.startswith("THE GOAL: a calm bill\nTHE METER: the bill")


def test_a_door_leads_to_the_next_of_the_path_first():
    path = path_of([edge("a", "b"), edge("a", "e", "CONTRASTS_WITH")])
    order = path.ids
    found = cp.doors(path, {("b", order[order.index("b") + 1]): "On to the next.", ("b", "a"): "Not a step."})
    assert [(d["target"], d["type"]) for d in found["a"]] == [("b", "LEADS_TO"), ("e", "CONTRASTS_WITH")]
    assert [d["type"] for d in found["b"]] == ["NEXT"]


def test_the_frame_may_speak_of_teams_but_names_nothing_else_an_answer_proposes():
    def named(name):
        entity = SimpleNamespace(name=name, aliases=[], evidence=name)
        q = dataclasses.replace(question("a"), decomposition=SimpleNamespace(entities=[entity]))
        q.doc["prompt"]["answers"][2] = f"Require {name} to rewrite every document in one template"
        return q

    text = "Other teams have faced this, and the team reads their cases."
    assert cp._given_away("opening", text, [named("teams")]) == []
    assert (
        "(the text says 'others')"
        in cp._given_away("opening", "It fails on some and not on others.", [named("other")])[0]
    )
    assert cp._given_away("opening", f"{text} Templates help.", [named("template")])
    assert cp._given_away(
        "opening", "Require teams to rewrite every document in one template.", [named("teams")]
    )


def test_the_lines_between_unrelated_questions_are_varied_and_give_nothing_away():
    pairs = [(question("a"), question("b")), (question("b"), question("c")), (question("c"), question("d"))]
    good = [
        "Finance opens another invoice and finds it grew again on quiet days.",
        "Across town, a team watches the same report climb every single week.",
        "Somebody asks why a small change made the invoice so much larger.",
    ]
    assert cp.passage_errors({"lines": good}, pairs) == []
    assert "exactly 3" in cp.passage_errors({"lines": good[:2]}, pairs)[0]
    same = ["The team sees its invoice grow again on every quiet day."] * 3
    assert "all start with" in cp.passage_errors({"lines": same}, pairs)[0]
    leaky = [good[0], good[1], "Somebody asks whether cache_control would make the invoice smaller."]
    assert "step 3" in cp.passage_errors({"lines": leaky}, pairs)[0]
    assert (
        '"the player"'
        in cp.passage_errors(
            {"lines": [*good[:2], "An invoice jumps overnight and the player must say why it did."]}, pairs
        )[0]
    )
    bank = question("d", paragraph="Dunmore Bank adds an assistant to its app.")
    named = [*good[:2], "At Dunmore, an invoice jumps overnight and nobody knows why."]
    assert (
        "names a company (Dunmore)"
        in cp.passage_errors({"lines": named}, [*pairs[:2], (pairs[2][0], bank)])[0]
    )


def test_a_section_of_one_problem_is_a_campaign_of_one_act():
    path = path_of([edge("a", "b")], acts=("x",))
    assert len(path.acts) == 1 and len(path.ids) == 5
    draft = {**DRAFT, "acts": DRAFT["acts"][:1], "bridges": []}
    assert cp.reply_errors(draft, ACTS[:1]) == []
    texts = {**draft, "acts": {"x": draft["acts"][0]}, "bridges": {}}
    told = cp.with_texts({"acts": [{"hub": "x", "question_ids": path.ids}]}, texts)
    assert told["bridges"] == [] and told["acts"][0]["title"] == "Read the bill"


def test_a_refresh_keeps_acts_and_lines_and_writes_no_theme(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "draft_campaign", Path(__file__).resolve().parents[1] / "scripts" / "draft_campaign.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    questions = [question(i, hubs=("x",), difficulty=1) for i in "abcd"]
    hashes = {q.id: script.text_hash(q.doc) for q in questions}
    before = cp.main_path(questions, [edge("a", "b")], ["x"])
    lines = {("b", "c"): "Old line on to c.", ("c", "d"): "Old line on to d."}
    campaign = {
        "domain": "cost",
        "kind": "developer",
        "goal_brief": "g",
        "meter_brief": "m",
        "ica": {"attempts": 1},
        "path": [{"hub": "x", "question_ids": before.ids}],
        "doors": cp.doors(before, lines),
        "hashes": hashes,
    }
    assert before.ids == list("abcd") and script.unchanged(campaign, before, questions)
    assert script.lines_of(campaign, questions) == lines
    assert script.lines_of({**campaign, "hashes": {**hashes, "d": "edited"}}, questions) == {
        ("b", "c"): lines["b", "c"]
    }

    edges = [edge("a", "b"), edge("c", "d", "DEEPENS")]
    after = cp.main_path(questions, edges, ["x"])
    assert not script.unchanged(campaign, after, questions)

    def no_model(_settings):
        raise AssertionError("every step has a line already")

    monkeypatch.setattr(script, "build_llm", no_model)
    monkeypatch.setattr(script.themes, "save_theme", no_model)
    args = argparse.Namespace(domain="cost", kind="developer", out=tmp_path / "c.json", model="m")
    draft = {**campaign, "path": [{"hub": "x", "question_ids": after.ids}]}
    assert (
        asyncio.run(script.finish(args, questions, edges, draft, script.lines_of(campaign, questions))) == 0
    )
    written = json.loads(args.out.read_text(encoding="utf-8"))
    assert written["path"] == [{"hub": "x", "question_ids": list("abcd")}] and written["ica"] == {
        "attempts": 1
    }
    assert [d["type"] for i in "abc" for d in written["doors"][i]] == ["LEADS_TO", "NEXT", "DEEPENS"]
    assert written["doors"]["b"][0]["line"] == "Old line on to c."


# --- a part of a campaign ---------------------------------------------------------------


def door(target, kind="LEADS_TO", answer=None):
    return {"target": target, "type": kind, "answer": answer, "line": f"to {target}"}


MEMBERS = {"a": ["1", "3"], "b": ["2", "4"], "c": ["5", "6", "4"], "d": ["7"]}


def whole():
    """Three acts: `a` and `b` share the first, mixed; question 4 is of `c` too."""

    def text(name):
        return {"title": f"T-{name}", "intro": f"I-{name}", "outro": f"O-{name}"}

    return {
        "domain": "x",
        "kind": "dev",
        "title": "T",
        "goal": "G",
        "opening": "OPEN",
        "meter": {},
        "acts": [
            {"hub": "a", "hubs": ["a", "b"], "question_ids": ["1", "2", "3", "4"], **text("ab")},
            {"hub": "c", "question_ids": ["5", "6"], **text("c")},
            {"hub": "d", "question_ids": ["7"], **text("d")},
        ],
        "bridges": ["AB-C", "C-D"],
        "endings": {"good": "WHOLE"},
        "doors": {
            "1": [door("2", "NEXT"), door("3", "REPAIRS", 0), door("5")],
            "2": [door("3")],
            "3": [door("4")],
            "5": [door("6"), door("1")],
            "6": [],
            "7": [],
        },
        "joins": {
            "1": [{"target": "3", "line": "JOIN-13"}],
            "2": [{"target": "4", "line": "JOIN-24"}],
            "6": [{"target": "4", "line": "JOIN-64"}],
        },
        "short": {
            "opening": "SHORT",
            "endings": {"good": "PART"},
            "parts": {h: text(h) for h in "ab"},
            "acts": {h: {"intro": f"ALONE-I-{h}", "outro": f"ALONE-O-{h}"} for h in "acd"},
        },
    }


def acts_of(campaign):
    return [(a["hub"], a["title"], a["question_ids"]) for a in campaign["acts"]]


def test_a_shared_act_played_in_part_has_that_problems_texts_and_lines():
    short = cp.short_campaign(whole(), ["a"], MEMBERS)
    assert acts_of(short) == [("a", "T-a", ["1", "3"])]
    assert (short["opening"], short["endings"], short["bridges"], short["goal"]) == (
        "SHORT",
        {"good": "PART"},
        [],
        "G",
    )
    # The repair is only for its own mistake, so the step to 3 needs the join as well.
    assert [(d["type"], d["target"], d["line"]) for d in short["doors"]["1"]] == [
        ("REPAIRS", "3", "to 3"),
        ("NEXT", "3", "JOIN-13"),
    ]
    assert short["doors"]["3"] == []


def test_a_question_of_an_act_not_picked_closes_the_act_of_its_picked_problem():
    short = cp.short_campaign(whole(), ["c", "d"], MEMBERS)
    assert acts_of(short) == [("c", "T-c", ["5", "6", "4"]), ("d", "T-d", ["7"])]
    assert short["doors"]["6"][0]["line"] == "JOIN-64" and [d["target"] for d in short["doors"]["5"]] == ["6"]
    assert short["bridges"] == ["C-D"]


def test_a_bridge_stays_only_between_whole_neighbours():
    assert cp.short_campaign(whole(), ["b", "c"], MEMBERS)["bridges"] == [""]
    assert cp.short_campaign(whole(), ["a", "b", "d"], MEMBERS)["bridges"] == [""]
    both = cp.short_campaign(whole(), ["a", "b", "c"], MEMBERS)
    assert both["bridges"] == ["AB-C"] and both["acts"][0]["title"] == "T-ab"


@pytest.mark.parametrize(
    ("picked", "told"),
    [
        # Cut acts have their problems' texts, whole ones without a neighbour their own.
        ("c", ["ALONE-O-c"]),
        ("ab", ["ALONE-O-a"]),
        ("ac", ["O-a", "ALONE-O-c"]),
        ("abd", ["ALONE-O-a", "ALONE-O-d"]),
        # The first act runs on into the second as in the campaign; the second ends the pick.
        ("abc", ["O-ab", "ALONE-O-c"]),
        # The campaign's last act ends the pick too: its outro is about the whole goal.
        ("cd", ["ALONE-O-c", "ALONE-O-d"]),
    ],
)
def test_a_whole_act_keeps_its_texts_only_between_its_neighbours(picked, told):
    acts = cp.short_campaign(whole(), list(picked), MEMBERS)["acts"]
    assert [a["outro"] for a in acts] == told
    assert [a["intro"] for a in acts] == [t.replace("O-", "I-") for t in told]


def test_a_campaign_loaded_without_texts_for_acts_alone_keeps_its_own():
    campaign = whole()
    del campaign["short"]["acts"]
    assert cp.short_campaign(campaign, ["c"], MEMBERS)["acts"][0]["outro"] == "O-c"


def test_an_act_alone_points_at_no_other_act():
    asked = [question("q")]
    fine = {
        "intro": "The team reads cases where the bill moves and nobody can say what moved it at all.",
        "outro": "The team can now say what each part of the bill is for.",
    }
    assert cp.alone_errors({"acts": [fine]}, asked, [[]]) == []
    assert "exactly 2" in cp.alone_errors({"acts": [fine]}, asked, [[], []])[0]
    for change in (
        {"outro": fine["outro"] + " Still open: how the long inputs are paid for."},
        {"outro": fine["outro"] + " The overnight work has not been touched yet, not yet."},
        {"intro": "With results in hand, " + fine["intro"]},
        {"intro": "Now the bill. " + fine["intro"]},
    ):
        assert "may not be played" in cp.alone_errors({"acts": [{**fine, **change}]}, asked, [[]])[0]
    system, user = cp.alone_messages(
        "Beanhouse",
        {**whole(), "acts": {"a": {"title": "T", "intro": "I", "outro": "O"}}},
        [{"key": "a", "symptoms": ["s"], "learned": ["l"]}],
        "{}",
    )
    assert "{{" not in system and "Beanhouse" in system and "ACT 1: T\nINTRO: I\nOUTRO: O" in user


def test_two_of_three_problems_of_an_act_keep_its_title():
    campaign = whole()
    campaign["acts"][0]["hubs"] = ["a", "b", "z"]
    act = cp.short_campaign(campaign, ["b", "a"], MEMBERS)["acts"][0]
    assert (act["hub"], act["title"], act["intro"], act["outro"]) == ("a", "T-ab", "I-a I-b", "O-a O-b")


def test_all_problems_are_the_campaign_and_none_or_no_texts_is_no_campaign():
    campaign = whole()
    before = copy.deepcopy(campaign)
    assert cp.short_campaign(campaign, ["d", "c", "b", "a", "new"], MEMBERS) is campaign
    assert cp.short_campaign(campaign, ["new"], MEMBERS) is None
    cp.short_campaign(campaign, ["c"], MEMBERS)
    assert campaign == before
    del campaign["short"]
    assert cp.short_campaign(campaign, ["a"], MEMBERS) is None


def test_the_joins_are_the_steps_any_pick_makes_without_a_door():
    campaign = whole()
    assert cp.missing_joins(campaign["acts"], campaign["doors"], MEMBERS) == [
        ("1", "3"),
        ("2", "4"),
        ("6", "4"),
    ]


def test_the_short_texts_gate():
    asked = [question("q")]
    part = {
        "title": "Bills Nobody Expected",
        "intro": "The team reads cases where the bill moves and nobody can say what moved it at all.",
        "outro": "The team can now say what each part of the bill is for.",
    }
    parsed = {
        "opening": "The team wants one bill that finance can read. This time it looks at one part of the work only.",
        "endings": dict.fromkeys(
            ("good", "mixed", "bad"),
            "The bill comes in close to what finance expected and the team keeps on working.",
        ),
        "parts": [part],
    }
    assert cp.short_errors(parsed, asked, [[]], "Monthly Bill") == []
    assert "exactly 2" in cp.short_errors(parsed, asked, [[], []], "Monthly Bill")[0]
    parsed["endings"]["good"] = (
        "The Monthly Bill ends high and the team is glad about what it has learned here."
    )
    assert "names the meter" in cp.short_errors(parsed, asked, [[]], "Monthly Bill")[0]
    system, user = cp.short_messages(
        "Beanhouse",
        {**whole(), "acts": {"a": {"title": "T-a"}}, "meter": {"name": "M", "levels": ["x"]}},
        [{"problem": "P", "symptoms": ["s"], "learned": ["l"]}],
        "{}",
    )
    assert "{{" not in system and "Beanhouse" in system and "TOPIC 1: P" in user


def test_joins_are_kept_while_needed_and_only_new_ones_are_asked(monkeypatch, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "draft_campaign", Path(__file__).parents[1] / "scripts" / "draft_campaign.py"
    )
    dc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dc)
    questions = [question(i) for i in "1234567"]
    campaign = {
        "path": [{k: a[k] for k in ("hub", "hubs", "question_ids") if k in a} for a in whole()["acts"]],
        "doors": whole()["doors"],
        "hashes": {q.id: dc.text_hash(q.doc) for q in questions},
        "joins": {"1": [{"target": "3", "line": "KEPT"}], "5": [{"target": "7", "line": "NOT NEEDED"}]},
    }
    asked = []

    async def ask(args, pairs):
        asked.extend((a.id, b.id) for a, b in pairs)
        return {(a.id, b.id): "NEW" for a, b in pairs}, argparse.Namespace(attempts=1, total_tokens=1)

    monkeypatch.setattr(dc, "ask_lines", ask)
    args = argparse.Namespace(domain="x", kind="dev", out=tmp_path / "x.json")
    assert asyncio.run(dc.add_joins(args, questions, MEMBERS, campaign)) == 0
    written = json.loads(args.out.read_text(encoding="utf-8"))
    assert asked == [("2", "4"), ("6", "4")]
    assert {a: [j["line"] for j in js] for a, js in written["joins"].items()} == {
        "1": ["KEPT"],
        "2": ["NEW"],
        "6": ["NEW"],
    }
    assert written["doors"] == campaign["doors"]
    asked.clear()
    args.out.unlink()
    asyncio.run(dc.add_joins(args, questions, MEMBERS, written))
    assert not asked and not args.out.exists()
