"""`rag.distances`: how near the vault's groupings are (hubs, map domains, categories)."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("lancedb")

import numpy as np

from claude_exam.rag import indexer
from claude_exam.rag.distances import (
    Problem,
    _Item,
    compare,
    distances,
    ref_table,
    resolve_ref,
)
from claude_exam.rag.store import VaultIndex
from rag_fixtures import SUBAGENT, TOKEN, FakeEmbedder, make_vault

ROOT = Path(__file__).resolve().parents[1]


def item(key: str, *v: float) -> _Item:
    vec = np.asarray(v, dtype=np.float32)
    return _Item(key, key.upper(), f"Questions/{key}.md", vec / np.linalg.norm(vec))


def test_a_member_is_compared_with_its_group_left_out():
    # A and B are a tight pair on x; c sits on y but was put in group X.
    items = {
        "a": item("a", 1, 0.05, 0),
        "b": item("b", 1, -0.05, 0),
        "c": item("c", 0.1, 1, 0),
        "d": item("d", 0, 1, 0.1),
        "e": item("e", 0, 1, -0.1),
    }
    report = compare(items, {"X": ["a", "b", "c"], "Y": ["d", "e"]}, by="problem")
    (misfit,) = report.misfits
    assert (misfit.item, misfit.group, misfit.best.group) == ("c", "X", "Y")
    # Left out, c's own score is against a and b only: far below the full centroid's.
    assert misfit.own < 0.2 and misfit.margin > 0.7
    assert report.stats["grouped"] == 5 and report.stats["misfits"] == 1


def test_a_lone_member_has_no_cohesion_and_is_never_a_misfit():
    items = {"a": item("a", 1, 0), "b": item("b", 0, 1), "c": item("c", 0.1, 1)}
    report = compare(items, {"X": ["a"], "Y": ["b", "c"]}, by="problem")
    by_name = {g.group: g for g in report.groups}
    assert by_name["X"].cohesion is None and by_name["Y"].cohesion is not None
    assert report.misfits == []


def test_pairs_list_shared_members_and_placements_flag_no_close_group():
    items = {
        "a": item("a", 1, 0.1, 0),
        "b": item("b", 1, -0.1, 0),
        "c": item("c", 1, 0, 0.1),
        "d": item("d", 1, 0, 0),  # ungrouped, on X's centroid
        "z": item("z", 0, 0, 1),  # ungrouped, near nothing
    }
    report = compare(items, {"X": ["a", "b"], "W": ["b", "c"]}, by="problem")
    (pair,) = report.pairs
    assert {pair.a, pair.b} == {"X", "W"} and pair.shared == ["b"]
    placed = {p.item: p for p in report.placements}
    assert placed["d"].no_close_group is False
    assert placed["z"].no_close_group is True
    assert report.placements[0].item == "d"  # best placed first


def test_group_filter_and_unknown_group():
    items = {k: item(k, *v) for k, v in {"a": (1, 0), "b": (1, 0.1), "c": (0, 1), "d": (0.1, 1)}.items()}
    groups = {"X": ["a", "b"], "Y": ["c", "d"]}
    report = compare(items, groups, by="problem", group="X")
    assert [g.group for g in report.groups] == ["X"]
    assert all("X" in (p.a, p.b) for p in report.pairs)
    with pytest.raises(LookupError, match="known: X, Y"):
        compare(items, groups, by="problem", group="nope")


def qlib():
    spec = importlib.util.spec_from_file_location("qlib", ROOT / "scripts" / "qlib.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "ref",
    ["sub-key", "Subagents Know Little", "subagents know little", "Other", "other-key", "missing"],
)
def test_refs_resolve_as_qlib_resolves_them(ref):
    problems = [
        Problem("Subagents know little", "sub-key", []),
        Problem("Other", None, []),
        Problem("other-key", "x-key", []),  # a title that looks like a key
    ]
    by_ref = {}
    for p in problems:
        if p.key:
            by_ref[p.key] = p.title
    for p in problems:
        by_ref.setdefault(p.title.lower(), p.title)
    ours = resolve_ref(ref_table(problems), ref)
    assert (ours.title if ours else None) == qlib().resolve_problem_ref(by_ref, ref)


@pytest.fixture
def env(tmp_path):
    vault = make_vault(tmp_path / "vault")
    (vault / "Wiki" / "problems.json").write_text(
        json.dumps(
            {
                "problems": [
                    {"key": "subagents", "title": "Subagents", "questions": [SUBAGENT["id"]]},
                    {"title": "Tokens", "questions": [TOKEN["id"]]},
                ]
            }
        ),
        encoding="utf-8",
    )
    (vault / "Wiki" / "capability_map.json").write_text(
        json.dumps(
            {
                "domains": [
                    {
                        "key": "agents",
                        "title": "Agents",
                        "capabilities": [{"title": "Delegation", "problems": ["subagents"]}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    index = VaultIndex(tmp_path / "index", 64)
    indexer.sync(vault, index, FakeEmbedder())
    return vault, index


def test_distances_over_the_vault(env):
    vault, index = env
    report = distances(index, vault, by="problem")
    assert {g.group for g in report.groups} == {"Subagents", "Tokens"}
    assert report.stats["items"] == 2 and report.stats["no_vector"] == 0

    report = distances(index, vault, by="domain")
    assert [g.group for g in report.groups] == ["Agents"]
    # Tokens is in no capability: it is placed, with Agents as its nearest domain.
    assert [p.item for p in report.placements] == ["Tokens"]
    assert report.placements[0].nearest[0].group == "Agents"

    report = distances(index, vault, by="capability")
    assert [g.group for g in report.groups] == ["Agents › Delegation"]

    report = distances(index, vault, by="category", section_kind="case")
    assert {g.group for g in report.groups} == {"Claude"}  # the frontmatter category

    report = distances(index, vault, by="objective")
    assert {g.group for g in report.groups} == {"Subagent context", "Claude Code in CI"}

    with pytest.raises(ValueError):
        distances(index, vault, by="nope")
