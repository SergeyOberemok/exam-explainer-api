import pytest

pytest.importorskip("lancedb")

from rag_fixtures import OBJECTIVE, SUBAGENT, SYNTHESIS, question_note

from claude_exam.rag.chunking import chunk_note, clean, split_text
from claude_exam.rag.notes import in_scope, link_target, parse_note

QPATH = "Questions/Agents and Workflows/Subagent gets PR specifics through the delegation prompt.md"


def test_scope():
    assert in_scope("Questions/Claude/A.md")
    assert in_scope("Wiki/Objectives/B.md")
    assert in_scope("index.md")
    for path in (
        "log.md",
        "raw/x.md",
        "Templates/T.md",
        ".rag/x.md",
        "Wiki/.hidden/x.md",
        "Questions/a.json",
    ):
        assert not in_scope(path)


def test_question_note_fields():
    note = parse_note(QPATH, question_note(SUBAGENT))
    assert note.kind == "question"
    assert note.note_id == SUBAGENT["id"]
    assert note.title == SUBAGENT["title"]
    assert note.chapter == "Know the Legacy"
    assert note.objectives == ["Subagent context"]
    assert note.correct == ["b"]
    assert note.difficulty == 2
    assert link_target("[[A|alias]]") == "A"


def test_question_chunks():
    chunks = chunk_note(parse_note(QPATH, question_note(SUBAGENT)))
    by_kind = {c.section_kind: c for c in chunks}
    assert [c.section_kind for c in chunks] == [
        "case",
        "answer",
        "option",
        "misconception",
        "option",
        "playthrough",
        "resolution",
    ]
    belief = by_kind["misconception"]
    assert belief.text == f"Misconception: {SUBAGENT['misconception']}"  # no breadcrumb
    assert (belief.option, belief.is_correct) == ("a", False)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.id.startswith(SUBAGENT["id"] + "#") for c in chunks)

    case = by_kind["case"].text
    assert case.startswith(f"Question: {SUBAGENT['title']} › Case")
    assert SUBAGENT["question"] in case and SUBAGENT["beat"] in case
    assert "[!" not in case and "> " not in case

    answer = by_kind["answer"].text
    assert SUBAGENT["explanation"] in answer and "Show the answer" not in answer

    a, b = [c for c in chunks if c.section_kind == "option"]
    assert (a.option, a.is_correct, b.option, b.is_correct) == ("a", False, "b", True)
    assert "Option a (wrong)" in a.text and SUBAGENT["why_a"] in a.text
    assert (
        SUBAGENT["misconception"] in a.text
        and a.text.count(SUBAGENT["misconception"]) == 1
    )
    assert "Option b (correct)" in b.text and "Why correct" in b.text

    play = by_kind["playthrough"].text
    assert "flowchart" not in play and "Ask:" in play
    assert "Know the Legacy" in play and "[[" not in play
    assert "Subagent context" in by_kind["playthrough"].links
    assert SUBAGENT["rule"] in by_kind["resolution"].text


def test_the_explainer_is_a_chunk_of_its_own_and_not_in_the_case():
    plain = question_note(SUBAGENT)
    callout = (
        "> [!tip]- In simple words (shows the answer)\n> **What is going on:** the cause.\n>\n"
        "> | Option | Does it hold? |\n> | --- | --- |\n> | a | no |\n\n"
    )
    assert plain.count("### Answer\n") == 1
    told = chunk_note(parse_note(QPATH, plain.replace("### Answer\n", callout + "### Answer\n")))
    (explainer,) = [c for c in told if c.section_kind == "explainer"]
    assert "the cause." in explainer.text and "| a | no |" in explainer.text
    # Every other chunk is what it was without it.
    assert [c for c in told if c is not explainer] == chunk_note(parse_note(QPATH, plain))


def test_title_skips_code_fences_and_bare_hashes():
    body = "Intro\n\n```bash\n# run the export\n```\n#\nnot a title\n\n# Real title  \n"
    assert parse_note("Wiki/Synthesis/x.md", body).title == "Real title"
    no_heading = "```\n# comment\n```\n~~~\n# other\n~~~\nText\n"
    assert parse_note("Wiki/Synthesis/Fallback.md", no_heading).title == "Fallback"
    assert parse_note("Wiki/x.md", "## Section\n# Top\n").title == "Top"


def test_wiki_page_chunks():
    note = parse_note("Wiki/Objectives/Subagent context.md", OBJECTIVE)
    assert (note.kind, note.note_id, note.category) == (
        "objective",
        note.path,
        "Agentic Architecture & Orchestration",
    )
    chunks = chunk_note(note)
    kinds = [(c.section_kind, c.section) for c in chunks]
    assert kinds == [
        ("overview", "overview"),
        ("section", "Questions (1)"),
        ("synthesis", "Synthesis"),
    ]
    assert all("generated" not in c.text for c in chunks)
    assert "Subagents start with nothing" in chunks[-1].links

    synthesis = chunk_note(
        parse_note("Wiki/Synthesis/Subagents start with nothing.md", SYNTHESIS)
    )
    assert {c.section_kind for c in synthesis} == {"synthesis"}
    assert synthesis[0].text.startswith("Synthesis: Subagents start with nothing")
    assert synthesis[0].text.count("A subagent knows only its delegation prompt.") == 1


def test_clean_and_split():
    assert (
        clean("> [!tip]- Title\n> body [[A|b]] and [[C]]\n<!-- x -->")
        == "Title\nbody b and C"
    )
    long = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(20))
    pieces = split_text(long, 800)
    assert len(pieces) > 1 and all(len(p) <= 800 for p in pieces)
    one_line = "Sentence here. " * 200
    assert all(len(p) <= 800 for p in split_text(one_line, 800))


def test_answer_steps_diagram_in_a_strategy_is_not_embedded():
    plain = question_note(SUBAGENT)
    head = "> [!failure]- a. "
    start = plain.index(head)
    line_end = plain.index("\n", start) + 1
    diagram = '> ```mermaid\n> flowchart TD\n>   n1(["Start"])\n>   n1 --> n2(["Done"])\n> ```\n>\n'
    with_steps = plain[:line_end] + diagram + plain[line_end:]
    texts = lambda md: [(c.id, c.text) for c in chunk_note(parse_note(QPATH, md))]  # noqa: E731
    assert texts(with_steps) == texts(plain)
