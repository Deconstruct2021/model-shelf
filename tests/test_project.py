"""The repo stays a small, offline, stdlib tool with the licence and CI the project asks for."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "model_shelf"


def _tree(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"))


def test_runtime_imports_stay_in_the_standard_library():
    banned = {"pickle", "urllib", "requests", "httpx", "socket", "aiohttp"}
    for path in SRC.rglob("*.py"):
        for node in ast.walk(_tree(path)):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] not in banned, f"{path.name} imports {name}"
        text = path.read_text(encoding="utf-8")
        assert "pickle.load" not in text
        assert "pickle.Unpickler" not in text


def test_licence_readme_and_workflow():
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 Deconstruct" in licence
    assert "MIT License" in licence

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://github.com/Deconstruct2021/model-airlock" in readme
    assert "https://github.com/Deconstruct2021/hf-verify" in readme
    assert "hard link" in readme.lower()
    assert "Developer Mode" in readme
    assert "--apply" in readme
    assert "undo" in readme.lower()

    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "contents: read" in workflow
    assert "contents: write" not in workflow
    assert "ubuntu-latest" in workflow
    assert "windows-latest" in workflow
    assert "macos-latest" in workflow
    assert '"3.10"' in workflow
    assert '"3.12"' in workflow

    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dev = ["pytest>=8"]' in project
    assert "requires-python" in project
    assert 'model-shelf = "model_shelf.cli:main"' in project

    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "pytest" in contributing
    assert "standard library" in contributing.lower()
