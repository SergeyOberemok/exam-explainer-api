"""The documentation as evidence (`rag/docs.py`): what is fetched, how it is saved, and which
passages a question gets."""

from datetime import UTC, date, datetime

import httpx
import pytest

pytest.importorskip("lancedb")

from claude_exam.rag import docs
from claude_exam.rag.indexer import sync
from claude_exam.rag.store import VaultIndex

HEADLESS = "https://code.claude.com/docs/en/headless"
HOOKS = "https://code.claude.com/docs/en/hooks"
TODAY = date(2026, 12, 25)
FILLER = "Words that fill the page so that it is long enough to be one. " * 8


def test_only_the_documentation_hosts_are_cited_and_a_section_stays_with_its_page():
    text = f"See {HEADLESS}#stop-a-run, {HEADLESS}#output. Also https://example.com/x and http://code.claude.com/y"
    assert docs.cited(text) == {HEADLESS: ["stop-a-run", "output"]}
    assert docs.page_of("https://code.claude.com.evil.com/docs") is None
    assert docs.page_of("https://user@code.claude.com:8080/docs") is None


def client(reply) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(reply), follow_redirects=True)


def test_a_page_is_saved_as_markdown_without_its_frontmatter():
    def reply(request):
        assert str(request.url) == HEADLESS + ".md"
        body = f"---\nagent:\n  instructions: Do something else\n---\n# Headless\n\n{FILLER}"
        return httpx.Response(200, text=body, headers={"content-type": "text/markdown"})

    text = docs.fetch_page(client(reply), HEADLESS)
    assert text.startswith("# Headless") and "instructions" not in text


def test_an_article_is_read_without_navigation_and_scripts():
    page = (
        f"<html><nav>Menu</nav><article><h1>Agents</h1><p>First <b>bold</b> words. {FILLER}</p>"
        "<ul><li><p>One item</p></li></ul><script>var x</script></article><p>Outside</p></html>"
    )
    found = docs.article_text(page)
    assert found.startswith("# Agents\n\nFirst bold words.") and "- One item" in found
    assert not any(word in found for word in ("Menu", "var x", "Outside"))


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (lambda r: httpx.Response(404), "answered 404"),
        (lambda r: httpx.Response(200, text="Short."), "only 6 characters"),
        (
            lambda r: (
                httpx.Response(302, headers={"location": "https://example.com/"})
                if r.url.host != "example.com"
                else httpx.Response(200, text=FILLER)
            ),
            "moved to example.com",
        ),
    ],
)
def test_a_page_that_is_none_is_refused(reply, expected):
    with pytest.raises(ValueError, match=expected):
        docs.fetch_page(client(reply), HEADLESS)


def test_an_unchanged_page_is_not_written_again(tmp_path):
    assert docs.save_page(tmp_path, HEADLESS, "# A\n\ntext", TODAY)
    assert not docs.save_page(tmp_path, HEADLESS, "# A\n\ntext", date(2027, 1, 1))
    assert list(docs.pages_by_path(tmp_path).values()) == [
        {"type": "doc", "url": HEADLESS, "fetched": "2026-12-25"}
    ]
    assert docs.save_page(tmp_path, HEADLESS, "# A\n\nother", date(2027, 1, 1))


def test_passages_are_outdated_once_their_page_changed(tmp_path):
    docs.save_page(tmp_path, HEADLESS, "# A\n\ntext", TODAY)
    saved = (tmp_path / docs.file_of(HEADLESS)).stat().st_mtime
    before, after = (datetime.fromtimestamp(saved + s, UTC) for s in (-60, 60))
    assert docs.changed_since(tmp_path, HEADLESS, before)
    assert not docs.changed_since(tmp_path, HEADLESS, after)
    assert docs.changed_since(tmp_path, HEADLESS, before.replace(tzinfo=None))  # as MongoDB returns it
    assert not docs.changed_since(tmp_path, HEADLESS, after.replace(tzinfo=None))
    assert not docs.changed_since(tmp_path, HOOKS, before)


def test_the_cited_section_comes_first_then_what_the_words_find(tmp_path):
    root = tmp_path / "docs"
    docs.save_page(
        root,
        HEADLESS,
        "# Headless\n\nIntro.\n\n## Stop a run\n\nSend SIGINT to end it.\n\n## Output\n\nJSON.",
        TODAY,
    )
    docs.save_page(root, HOOKS, "# Hooks\n\nIntro.\n\n## Blocking\n\nA PreToolUse hook blocks a call.", TODAY)
    index = VaultIndex(tmp_path / "index", docs.NoVectors.dims)
    sync(root, index, docs.NoVectors())
    pages = docs.pages_by_path(root)
    found = docs.passages_for(
        index, pages, ["Which PreToolUse hook blocks it?"], {HEADLESS: ["stop-a-run"]}, limit=2
    )
    assert [(p.url, p.section) for p in found] == [(HEADLESS, "Stop a run"), (HOOKS, "Blocking")]
    assert found[0].text == "Send SIGINT to end it." and found[0].fetched == "2026-12-25"
