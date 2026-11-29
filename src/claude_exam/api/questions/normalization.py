"""How the API cleans question text: `normalize_result` for what is stored (HTML stripped
on import, `text_hash` set), and `clean_question` / `clean_plain` (from the offline
extractor's `html_clean`) for what the pipeline and the evaluation page read. The rest of
the API imports them from here, so the cleaning has one entry point.

Changing what these return changes the messages every step sends, so it outdates every
stored step (input keys), and `normalize_result` feeds `text_hash`: keep them as they are.
"""

import html
import re

from claude_exam.api.scenario_catalog import text_hash
from claude_exam.html_clean import clean_plain, clean_question

__all__ = ["clean_plain", "clean_question", "normalize_result", "strip_html"]

_HTML_TAG_NAMES = (
    "a|b|i|u|p|br|hr|code|pre|strong|em|img|"
    "ul|ol|li|span|div|blockquote|table|thead|tbody|tr|td|th|h[1-6]"
)
_TAG_RE = re.compile(rf"</?(?:{_HTML_TAG_NAMES})(?:\s+[^>]*)?/?>", re.IGNORECASE)


def strip_html(text: str) -> str:
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    text = _TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_result(item: dict, source: str) -> dict:
    item = dict(item)
    item.pop("_class", None)
    item.pop("id", None)
    item.pop("question_plain", None)
    item["source"] = source

    prompt = dict(item.get("prompt") or {})
    if "question" in prompt:
        prompt["question"] = strip_html(prompt["question"])
    if "answers" in prompt:
        prompt["answers"] = [strip_html(a) for a in prompt["answers"]]
    if "feedbacks" in prompt:
        prompt["feedbacks"] = [strip_html(f) for f in prompt["feedbacks"]]
    if "explanation" in prompt:
        prompt["explanation"] = strip_html(prompt["explanation"])
    item["prompt"] = prompt
    # Identifies the question by its text and answers: an import skips a question the
    # bank already holds, and the story seed finds its question under any id.
    item["text_hash"] = text_hash(item)

    return item
