"""The borders of the packages: each may import only from itself and from those before it
in `ORDER`, so a feature can be read, tested and changed without the ones built on it.
Imports inside functions count too (one there is most often a cycle being hidden)."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

# From the base up. A name covers its whole package.
ORDER = [
    "claude_exam.paths",
    "claude_exam.html_clean",
    "claude_exam.api.core",
    "claude_exam.api.catalogs",
    "claude_exam.api.llm",
    "claude_exam.api.questions",
    "claude_exam.api.content",
    "claude_exam.api.findings",
    "claude_exam.knowledge",
    "claude_exam.api.game",
    "claude_exam.api.pipeline",
    "claude_exam.api.ingest",
    "claude_exam.api.evaluation",
    "claude_exam.api.indexes",
    "claude_exam.api.main",
    "claude_exam.cli",
]


def package_of(module: str) -> str | None:
    return next((p for p in ORDER if module == p or module.startswith(p + ".")), None)


def imports(path: Path) -> set[str]:
    """The project modules a file imports (`from package import module` as the module)."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("claude_exam"):
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names if alias.name.startswith("claude_exam")}
    return found


def modules_of(package: str) -> list[Path]:
    base = SRC / package.replace(".", "/")
    return sorted(base.rglob("*.py")) if base.is_dir() else [base.with_suffix(".py")]


@pytest.mark.parametrize("package", ORDER)
def test_a_package_imports_only_from_those_before_it(package):
    allowed = set(ORDER[: ORDER.index(package) + 1])
    wrong = [
        f"{path.relative_to(SRC).as_posix()} imports {name}"
        for path in modules_of(package)
        for name in sorted(imports(path))
        if package_of(name) not in allowed
    ]
    assert wrong == []


def test_every_api_module_belongs_to_a_package():
    listed = {path for package in ORDER for path in modules_of(package)}
    api = set((SRC / "claude_exam/api").rglob("*.py")) - {SRC / "claude_exam/api/__init__.py"}
    assert sorted(p.relative_to(SRC).as_posix() for p in api - listed) == []
