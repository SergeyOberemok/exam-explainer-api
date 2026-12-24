"""The keywords' matching rule (`text.find_spans`) and its stdlib copy in `scripts/qlib.py`,
which marks them in the vault's notes. No step picks keywords any more; the rule still
serves the game's `/highlights` route and the marks of a re-rendered note."""

import importlib.util
from pathlib import Path

import pytest

from claude_exam.api.core.text import find_spans

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def qlib():
    spec = importlib.util.spec_from_file_location("qlib", SCRIPTS / "qlib.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- the matching rule ----------

RULE_CASES = [
    ("A PreToolUse hook denies the call.", ["pretooluse hook"]),
    ("Set allowed_domains, not allowed_domain.", ["allowed_domain"]),
    ("The deny outranks allow; deny wins.", ["deny", "deny outranks allow"]),
    ("Use   async\n  output here", ["async output"]),
    ("Pass --max-turns 5 to the CLI.", ["--max-turns"]),
    ("denies, denied, deny.", ["deny"]),
    ("ask outranks allow", ["outranks", "ask outranks allow", "allow"]),
    ("", ["x"]),
    ("Nothing here", []),
]


@pytest.mark.parametrize("text,phrases", RULE_CASES)
def test_the_vault_and_the_api_find_the_same_spans(text, phrases):
    assert qlib().find_spans(text, phrases) == find_spans(text, phrases)


def test_the_rule_is_case_free_whole_word_longest_first_and_never_overlaps():
    text = "The deny outranks allow; a later deny wins, but denies nothing."
    spans = find_spans(text, ["deny", "Deny outranks allow"])
    assert [text[s:e] for s, e in spans] == ["deny outranks allow", "deny"]
    assert find_spans("allowed_domains", ["allowed"]) == []


# ---------- the vault ----------

NOTE = """---
id: "q1"
tags:
  - hooks
---

# Deny wins

### Question
A PreToolUse hook denies refunds. ==old mark== stays plain.
- **b.** Keep the deny hook; `deny` in code stays.

```mermaid
flowchart TD
  a ==>|deny| b
```

> [!success]- b. Keep the deny hook
> ```mermaid
> flowchart TD
>   n1 ==> n2
> ```
> The deny outranks allow, see [[Deny page]].

##### References
https://example.com/deny  deny
"""


def test_marking_a_note_is_markup_only_idempotent_and_skips_what_it_must():
    q = qlib()
    marked = q.mark_note(NOTE, ["deny", "PreToolUse hook", "deny outranks allow"])
    assert "A ==PreToolUse hook== denies refunds. old mark stays plain." in marked
    assert "- **b.** Keep the ==deny== hook; `deny` in code stays." in marked
    assert "> The ==deny outranks allow==, see [[Deny page]]." in marked
    assert "a ==>|deny| b" in marked and ">   n1 ==> n2" in marked
    assert "> [!success]- b. Keep the deny hook" in marked
    assert "https://example.com/deny  deny" in marked and 'id: "q1"' in marked
    assert q.unmark_note(marked) == q.unmark_note(NOTE)
    assert q.mark_note(marked, ["deny", "PreToolUse hook", "deny outranks allow"]) == marked
    # Without keywords the old highlights go.
    assert "==" not in q.mark_note(NOTE, []).split("```")[0]


def test_a_literal_double_equals_is_never_taken_for_a_mark():
    q = qlib()
    for text in (
        "Compare with if (a===b && c===d) before you call it.",
        "It retries while x==1 or y==2 in the loop.",
        'It stops when stop_reason == "end_turn" is seen.',
        "Inline `a==b and c==d` stays too.",
    ):
        note = f"### Question\n{text}"
        for phrases in ([], ["call it"], ["retries"], ["end_turn"]):
            marked = q.mark_note(note, phrases)
            assert q.unmark_note(marked) == note and q.same_words(marked, note)
            assert q.mark_note(marked, phrases) == marked
    assert q.mark_note("### Question\nx==1 or y==2", []) == "### Question\nx==1 or y==2"
    # The apply script's guard catches a lost `=` even where both sides unmark alike.
    assert not q.same_words("a=b", "a==b")


def test_no_mark_lands_next_to_an_escape_a_tag_or_an_equals_sign():
    q = qlib()
    note = "### Question\nWrap it in \\<thinking> tags, see Promise\\<Response> and word> or \\word x."
    phrases = ["<thinking> tags", "thinking", "Response", "word"]
    marked = q.mark_note(note, phrases)
    assert "\\<thinking> tags" in marked and "Promise\\<Response>" in marked
    assert "word> or \\word x" in marked
    assert q.same_words(marked, note) and q.mark_note(marked, phrases) == marked
    # A plain match beside them is still marked.
    assert q.mark_note("### Question\nthe word here", ["word"]) == "### Question\nthe ==word== here"
