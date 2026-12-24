"""The arguments several scripts take."""

import argparse
from typing import get_args

from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId


def script_parser(doc: str) -> argparse.ArgumentParser:
    """A parser described by the first paragraph of the script's docstring, with the
    optional database URL every script takes first."""
    parser = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    parser.add_argument("database_url", nargs="?")
    return parser


def add_model(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=list(get_args(ModelId)))


def add_section(parser: argparse.ArgumentParser):
    """Which questions (`questions.section_ids`): one of --domain, --chapter and --ids, and
    the exam they are of. Returns the group, for a script with more ways to choose."""
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--domain")
    which.add_argument("--chapter")
    which.add_argument("--ids")
    parser.add_argument("--kind", default="developer")
    return which
