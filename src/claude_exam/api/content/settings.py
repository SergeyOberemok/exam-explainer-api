"""The proper names of a question's own setting (its company), which a text that must read
on its own may not repeat."""

import re

from claude_exam.api.catalogs.scenarios import split_scenario

# A capitalised word that is followed by a possessive or a verb of running a business in
# the scenario paragraph's first sentence names the setting ("Swiftway Travel's ...").
_NAME = re.compile(
    r"\b([A-Z][a-z]{3,})(?:\s+[A-Z][A-Za-z]+)*(?:['\u2019]s?\b|,\s+(?:an?|the)\b|\s+(?:runs|has|gives|offers|classifies|uses)\b)"
)

# Words a sentence may start with, and products every question may name.
NOT_SETTING = frozenset(
    "claude anthropic code team teams the this that each every when their there these those "
    "messages bedrock github python google amazon azure customer customers user users".split()
)


def setting_names(doc: dict) -> list[str]:
    """The proper names of the question's own setting (its company), which a case must
    not repeat: read from the first sentence of its scenario paragraph."""
    question = (doc.get("prompt") or {}).get("question")
    paragraph, _stem = split_scenario(question)
    first = re.split(r"(?<=[.!?])\s", paragraph.strip(), maxsplit=1)[0]
    names = (m.group(1) for m in _NAME.finditer(first))
    return list(dict.fromkeys(n for n in names if n.lower() not in NOT_SETTING))
