"""The themes (`api/themes`): swapping one changes the texts and nothing else."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from claude_exam.api import collections, themes
from claude_exam.api.dependencies import get_async_campaigns_collection, get_async_game_theme_collection
from claude_exam.api.main import app
from claude_exam.api.scenario_catalog import BY_KEY, COMPANY, COMPANY_INTRO, SKIN, text_hash
from claude_exam.knowledge import campaign as cp
from claude_exam.knowledge import theme_draft as td
from fakes import FakeCollection
from test_campaign_rounds import answer, start, story  # noqa: F401  (fixture)
from test_game_v2 import many, no_backoff  # noqa: F401  (fixtures)
from test_question_links import edge, question

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lc = script("load_campaign")


def cafe(campaigns=()):
    """A made-up theme with every chapter, and texts for the campaigns given (key -> acts)."""
    return themes.Theme.model_validate(
        {
            "key": "cafe",
            "status": "approved",
            "company": "Beanhouse",
            "intro": "Beanhouse sells coffee.",
            "chapters": {
                k: {"title": f"Cafe {k}", "district": "Bar", "intro": f"In {k}.", "outro": f"Out {k}."}
                for k in BY_KEY
            },
            "campaigns": {key: texts(acts) for key, acts in dict(campaigns).items()},
        }
    )


def texts(acts, tone="cafe", parts=("a", "c")):
    return {
        "status": "approved",
        "title": f"{tone} title",
        "goal": f"{tone} goal",
        "opening": f"{tone} opening",
        "meter": {"name": tone, "levels": ["a", "b", "c", "d", "e"]},
        "acts": {
            a: {"title": f"{tone} {a}", "intro": f"{tone} intro {a}", "outro": f"{tone} outro {a}"}
            for a in acts
        },
        "bridges": {a: f"{tone} bridge {a}" for a in acts[:-1]},
        "endings": {k: f"{tone} {k}" for k in ("good", "mixed", "bad")},
        "short": {
            "status": "approved",
            "opening": f"{tone} short",
            "endings": {k: f"{tone} part {k}" for k in ("good", "mixed", "bad")},
            "parts": {
                h: {"title": f"{tone} {h}", "intro": f"{tone} in {h}", "outro": f"{tone} out {h}"}
                for h in parts
            },
            "acts": {a: {"intro": f"{tone} alone in {a}", "outro": f"{tone} alone out {a}"} for a in acts},
        },
    }


# --- the files --------------------------------------------------------------------------


def files():
    return lc.campaign_files()


def test_every_theme_file_reads_and_the_built_in_one_is_complete():
    for key in themes.theme_keys():
        assert themes.load_theme(key).key == key
    assert lc.faults(themes.load_theme(), files()) == []
    assert (themes.load_theme().company, themes.load_theme().intro) == (COMPANY, COMPANY_INTRO)
    assert list(SKIN) == list(BY_KEY)


def test_what_a_campaign_plays_names_no_company():
    companies = [themes.load_theme(k).company for k in themes.theme_keys()]
    assert files()
    for key, campaign in files().items():
        assert not themes.names_of(json.dumps(campaign, ensure_ascii=False), companies), key
        assert set(campaign) == {
            "domain",
            "kind",
            "status",
            "goal_brief",
            "meter_brief",
            "path",
            "ica",
            "doors",
            "joins",
            "hashes",
        }
        ids = [i for act in campaign["path"] for i in act["question_ids"]]
        assert len(ids) == len(set(ids)) and set(ids) == set(campaign["hashes"]) == set(campaign["doors"])
        # Every step inside an act has a line, whoever answers and however.
        for act in campaign["path"]:
            for a, b in zip(act["question_ids"], act["question_ids"][1:]):
                assert campaign["doors"][a][0]["target"] == b and campaign["doors"][a][0]["line"], (key, a)
        assert all(
            j["line"] and {a, j["target"]} <= set(ids) for a, js in campaign["joins"].items() for j in js
        )


def test_a_key_is_no_path():
    with pytest.raises(ValueError):
        themes.path_of("../secrets")


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda t: t["chapters"].pop("support"), "no text for the chapters support"),
        (lambda t: t["campaigns"].pop("x-dev"), "no texts for the campaign x-dev"),
        (lambda t: t["campaigns"]["x-dev"]["acts"].pop("b"), "its acts are a, b"),
        (lambda t: t["campaigns"]["x-dev"]["bridges"].clear(), "one bridge after each act"),
        (
            lambda t: t["campaigns"]["x-dev"].update(goal="Copperline grows"),
            "campaigns.x-dev.goal names another theme's company",
        ),
        (lambda t: t["campaigns"]["x-dev"].update(short=None), "x-dev: no short texts"),
        (lambda t: t["campaigns"]["x-dev"]["short"]["parts"].pop("c"), "short texts need parts for a, c"),
        (
            lambda t: t["campaigns"]["x-dev"]["short"].update(opening="Copperline"),
            "short.opening names another",
        ),
        (
            lambda t: t["campaigns"]["x-dev"]["short"]["acts"].pop("b"),
            "short texts need every act alone: a, b",
        ),
        (lambda t: t["chapters"]["support"].update(intro=" "), "chapters.support.intro is empty"),
    ],
)
def test_an_incomplete_theme_is_refused(change, expected):
    data = cafe({"x-dev": ["a", "b"]}).model_dump()
    acts, parts = {"x-dev": ["a", "b"]}, {"x-dev": ["a", "c"]}
    assert themes.theme_errors(themes.Theme.model_validate(data), BY_KEY, acts, ["Copperline"], parts) == []
    change(data)
    assert expected in "\n".join(
        themes.theme_errors(themes.Theme.model_validate(data), BY_KEY, acts, ["Copperline"], parts)
    )


# --- loading ----------------------------------------------------------------------------


class Recorder:
    """A database whose writes are recorded."""

    def __init__(self, questions):
        self.questions, self.writes = questions, []

    def __getitem__(self, name):
        outer = self

        class Collection:
            def find(self, *_):
                return outer.questions

            def bulk_write(self, writes):
                outer.writes.append((name, [w._doc for w in writes]))

            def replace_one(self, query, doc, upsert):
                outer.writes.append((name, [doc]))

        return Collection()


QUESTIONS = [{"_id": f"new-{n}", "prompt": {"question": f"Q{n}", "answers": ["a", "b"]}} for n in range(3)]


def small_campaign():
    hashes = {f"old-{n}": text_hash(q) for n, q in enumerate(QUESTIONS)}
    return {
        "domain": "x",
        "kind": "dev",
        "path": [
            {"hub": "a", "hubs": ["a", "c"], "question_ids": ["old-1", "old-0"]},
            {"hub": "b", "question_ids": ["old-2"]},
        ],
        "doors": {
            "old-1": [{"target": "old-0", "type": "NEXT", "answer": None, "line": "On."}],
            "old-0": [],
            "old-2": [],
        },
        "hashes": hashes,
    }


def test_loading_another_theme_replaces_only_the_texts():
    campaigns = {"x-dev": small_campaign()}
    stored = {}
    for tone in ("cafe", "bar"):
        theme = cafe({"x-dev": ["a", "b"]})
        theme.campaigns["x-dev"] = themes.CampaignTexts.model_validate(texts(["a", "b"], tone))
        db = Recorder(QUESTIONS)
        assert lc.load(db, theme, campaigns) == []
        # The theme is written last: it says which one the campaigns are told with.
        assert [name for name, _ in db.writes] == [collections.CAMPAIGNS, collections.GAME_THEME]
        assert "campaigns" not in db.writes[1][1][0] and db.writes[1][1][0]["company"] == "Beanhouse"
        stored[tone] = db.writes[0][1][0]
    one, two = stored["cafe"], stored["bar"]
    assert one["short"]["opening"] == "cafe short" and set(two["short"]) == {
        "opening",
        "endings",
        "parts",
        "acts",
    }
    assert one["title"] == "cafe title" and two["bridges"] == ["bar bridge a"]
    assert [a["question_ids"] for a in one["acts"]] == [["new-1", "new-0"], ["new-2"]]
    assert one["acts"][0]["hubs"] == ["a", "c"] and one["doors"]["new-1"][0]["target"] == "new-0"

    def played(doc):
        return (
            doc["doors"],
            doc["hashes"],
            [(a["hub"], a.get("hubs"), a["question_ids"]) for a in doc["acts"]],
        )

    assert played(one) == played(two)


def test_a_faulty_or_unapproved_theme_writes_nothing():
    db = Recorder(QUESTIONS)
    assert lc.load(db, cafe(), {"x-dev": small_campaign()})
    unread = cafe({"x-dev": ["a", "b"]})
    unread.status = "proposed"
    assert "not approved" in lc.load(db, unread, {"x-dev": small_campaign()})[0]
    # The vault names a campaign's page by its title.
    twice = {k: {**small_campaign(), "kind": k[2:]} for k in ("x-dev", "x-arch")}
    assert lc.load(db, cafe({k: ["a", "b"] for k in twice}), twice) == [
        "x-dev and x-arch have the same title"
    ]
    unread = cafe({"x-dev": ["a", "b"]})
    unread.campaigns["x-dev"].short.status = "proposed"
    assert lc.load(db, unread, {"x-dev": small_campaign()}) == ["x-dev: its short texts are not approved"]
    assert lc.load(db, cafe({"x-dev": ["a", "b"]}), {"x-dev": small_campaign()}, dry_run=True) == []
    assert db.writes == []


# --- the game ---------------------------------------------------------------------------

# What differs between any two rounds: the secret crates are drawn at random.
LUCK = {"round_id", "secret_ids", "skill_earned", "reveal_remaining"}
TEXT_FIELDS = {
    "title",
    "goal",
    "opening",
    "intro",
    "outro",
    "bridge",
    "levels",
    "name",
    "good",
    "mixed",
    "bad",
}


def without_texts(value):
    if isinstance(value, dict):
        return {k: without_texts(v) for k, v in value.items() if k not in TEXT_FIELDS | LUCK}
    return [without_texts(v) for v in value] if isinstance(value, list) else value


def test_a_round_plays_the_same_under_another_theme(story):  # noqa: F811
    ids, client = story
    stored = app.dependency_overrides[get_async_campaigns_collection]().docs[0]

    def play():
        base, body = start(client)
        order = [c["id"] for c in body["items"]]
        return [body, *(answer(client, base, i) for i in order), client.get(f"{base}/campaign").json()]

    before = play()
    told = cp.with_texts(copy.deepcopy(stored), texts(["one", "two"]))
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection([told])
    after = play()
    assert without_texts(before) == without_texts(after)
    assert before[-1]["title"] == "T" and after[-1]["title"] == "cafe title"
    assert len(before[-1]["meter"]["levels"]) == len(after[-1]["meter"]["levels"])
    assert after[-1]["endings"]["good"] == "cafe good"


def test_a_newer_question_of_any_of_an_acts_problems_closes_that_act(story):  # noqa: F811
    ids, client = story
    stored = app.dependency_overrides[get_async_campaigns_collection]().docs[0]
    # One act of both problems: the newer question is of the second.
    both = {
        **stored,
        "acts": [
            {**stored["acts"][0], "hubs": ["one", "two"], "question_ids": [ids[4], ids[2], ids[3], ids[0]]}
        ],
        "bridges": [],
    }
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection([both])
    base, body = start(client)
    assert [c["id"] for c in body["items"]] == [ids[4], ids[2], ids[3], ids[0], ids[1]]
    assert {w["station"] for w in body["walk"]} == {"one"}
    for i in ids:
        answer(client, base, i)
    assert client.get(f"{base}/campaign").json()["acts"][0]["finished"]


def test_the_story_shows_the_loaded_theme(many):  # noqa: F811
    _, client, _ = many
    built_in = client.get("/v2/game/story").json()
    assert (
        built_in["company"] == COMPANY
        and built_in["chapters"][0]["title"] == SKIN[built_in["chapters"][0]["key"]].title
    )
    shown = themes.ShownTheme.model_validate(cafe().model_dump()).model_dump()
    # A chapter added after the theme was loaded falls back to the built-in text.
    shown["chapters"].pop("support")
    app.dependency_overrides[get_async_game_theme_collection] = lambda: FakeCollection(
        [{"_id": "active", **shown}]
    )
    story_ = client.get("/v2/game/story").json()
    assert (story_["company"], story_["intro"]) == ("Beanhouse", "Beanhouse sells coffee.")
    by_key = {c["key"]: c for c in story_["chapters"]}
    assert (
        by_key["pipeline"]["title"] == "Cafe pipeline" and by_key["support"]["title"] == SKIN["support"].title
    )
    assert without_texts(story_["chapters"][0]["stages"]) == without_texts(built_in["chapters"][0]["stages"])
    route = client.get("/v2/game/routes/pipeline").json()
    assert (route["title"], route["district"]) == ("Cafe pipeline", "Bar")


# --- the draft --------------------------------------------------------------------------


def draft():
    model = themes.load_theme()
    places = [f"Corner {a}{b}" for a in "abc" for b in "wxyz"]
    return {
        "company": "Beanhouse",
        "intro": "Beanhouse " + "roasts and serves coffee in many towns " * 5,
        "chapters": [
            {
                "key": k,
                "title": f"Brew Batch {n}",
                "district": places[n],
                "intro": "The bar team wants help with "
                + " ".join(td.fixed_terms(c.intro))
                + " and more" * 9,
                "outro": "The bar runs well and nobody waits for long.",
            }
            for n, (k, c) in enumerate(model.chapters.items())
        ],
    }


def draft_errors(change=lambda d: None):
    parsed = draft()
    change(parsed)
    return "\n".join(td.reply_errors(parsed, themes.load_theme(), ["Copperline"]))


def test_a_good_draft_becomes_a_proposed_theme():
    assert draft_errors() == ""
    theme = td.theme_of(draft(), "cafe", list(BY_KEY))
    assert theme.status == "proposed" and list(theme.chapters) == list(BY_KEY)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda d: d["chapters"].pop(), "write each of these chapters once"),
        (
            lambda d: next(c for c in d["chapters"] if c["key"] == "support").update(
                intro="The bar team wants help " * 6
            ),
            "support intro lost get_customer",
        ),
        (
            lambda d: d["chapters"][0].update(outro="Copperline is happy and nobody waits for long."),
            "names another setting's company",
        ),
        (lambda d: d["chapters"][1].update(title=d["chapters"][0]["title"]), "is used already"),
        (lambda d: d["chapters"][0].update(title="The Front Desk"), "is used already"),
        (lambda d: d.update(intro="Someone roasts and serves coffee " * 7), "does not name the company"),
    ],
)
def test_the_drafts_gate_names_what_is_wrong(change, expected):
    assert expected in draft_errors(change)


def test_the_drafts_prompt_is_complete():
    system, user = td.messages(themes.load_theme(), "a chain of coffee shops", "{}")
    assert "{{" not in system and user.startswith("THE NEW COMPANY: a chain of coffee shops")
    assert "KEEP: get_customer, lookup_order, process_refund, escalate_to_human, 80%" in user


def test_small_problems_can_share_an_act():
    dc = script("draft_campaign")
    assert dc.act_groups("b+c,a", ["a", "b", "c"]) == {"b": ["b", "c"], "a": ["a"]}
    assert dc.path_entry(["b", "c"], ["1"]) == {"hub": "b", "hubs": ["b", "c"], "question_ids": ["1"]}
    assert dc.path_entry(["a"], ["1"]) == {"hub": "a", "question_ids": ["1"]}
    with pytest.raises(SystemExit):
        dc.act_groups("b,a", ["a", "b", "c"])


def test_only_the_best_act_orders_get_a_path():
    dc = script("draft_campaign")
    hubs = list("uvwxyz")
    questions = [question(h, hubs=(h,)) for h in hubs]
    ranked = cp.act_orders([edge(a, b) for a, b in zip(hubs, hubs[1:])], {h: h for h in hubs}, hubs)
    lines = dc.compare(questions, [], ranked, {h: h for h in hubs})
    assert len(ranked) == 720 and len(lines) == dc.COMPARED
    assert lines[0].startswith(" +5 | u > v > w > x > y > z |")
