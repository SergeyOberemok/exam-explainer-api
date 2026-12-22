"""The main path of a section and the gate of its campaign (`knowledge/campaign.py`)."""

import copy

import pytest

from test_question_links import edge, question

from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.knowledge import campaign as cp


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
        {"title": "Cut the waste", "intro": f"{WORDS}.", "outro": "Now set cache_control where it pays, and the invoice stays where finance expects it."},
    ],
    "bridges": ["The team can read its invoice now, and one part of it is far too large."],
    "endings": {k: f"{WORDS}." for k in ("good", "mixed", "bad")},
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
        (lambda d: d["acts"][1].update(intro=f"{WORDS}, so it tries cache_control."), "act 2 intro gives away"),
        # The first act's outro is read before the second act's questions.
        (lambda d: d["acts"][0].update(outro=f"{WORDS}, so it tries cache_control."), "act 1 outro gives away"),
    ],
)
def test_the_gate_names_what_is_wrong(change, expected):
    assert expected in errors(change)


def test_the_prompt_is_complete():
    system, user = cp.messages(
        "Copperline", {"title": "T", "intro": "I", "outro": "O"}, "a calm bill", "the bill",
        [{"problem": "P", "count": 1, "symptoms": ["seen"], "learned": ["known"]}] * 2,
        schema_skeleton(cp.CampaignReply))
    assert "{{" not in system and "(1 in all)" in system
    assert "ACT 2: P (1 questions)" in user and user.startswith("THE GOAL: a calm bill\nTHE METER: the bill")


def test_a_door_leads_to_the_next_of_the_path_first():
    path = path_of([edge("a", "b"), edge("a", "e", "CONTRASTS_WITH")])
    order = path.ids
    found = cp.doors(path, {("b", order[order.index("b") + 1]): "On to the next.", ("b", "a"): "Not a step."})
    assert [(d["target"], d["type"]) for d in found["a"]] == [("b", "LEADS_TO"), ("e", "CONTRASTS_WITH")]
    assert [d["type"] for d in found["b"]] == ["NEXT"]


def test_the_lines_between_unrelated_questions_are_varied_and_give_nothing_away():
    pairs = [(question("a"), question("b")), (question("b"), question("c")), (question("c"), question("d"))]
    good = ["Finance opens another invoice and finds it grew again on quiet days.",
            "Across town, a team watches the same report climb every single week.",
            "Somebody asks why a small change made the invoice so much larger."]
    assert cp.passage_errors({"lines": good}, pairs) == []
    assert "exactly 3" in cp.passage_errors({"lines": good[:2]}, pairs)[0]
    same = ["The team sees its invoice grow again on every quiet day."] * 3
    assert "all start with" in cp.passage_errors({"lines": same}, pairs)[0]
    leaky = [good[0], good[1], "Somebody asks whether cache_control would make the invoice smaller."]
    assert "step 3" in cp.passage_errors({"lines": leaky}, pairs)[0]
