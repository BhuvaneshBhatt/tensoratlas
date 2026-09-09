#!/usr/bin/env python3
"""Audit TensorAtlas architectural boundaries and source-code coherence."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PKG = SRC / "tensoratlas"
DOC = ROOT / "docs" / "developer"
VALID_OWNERS = {
    "semantics",
    "normalization",
    "realizations",
    "pipeline",
    "public_api",
    "compatibility",
    "compatibility_infrastructure",
    "internal",
    "transitional_implementation",
}
HISTORY_TERMS = (
    re.compile(r"\bmilestone\b", re.I),
    re.compile(r"\bphase[- ]?[0-9A-Za-z]+\b", re.I),
    re.compile(r"\bstage[- ]?[0-9]+\b", re.I),
    re.compile(r"\breconciled\b", re.I),
)


@dataclass(frozen=True)
class Violation:
    location: str
    reason: str

    def format(self) -> str:
        return f"{self.location}: {self.reason}"


def _module(path: Path) -> str:
    rel = path.relative_to(SRC).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    current = _module(path).split(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = current[: -node.level]
                if node.module:
                    base += node.module.split(".")
                yield node.lineno, ".".join(base)
            else:
                yield node.lineno, node.module or ""


def _duplicate_defs(tree: ast.AST):
    for scope in ast.walk(tree):
        body = getattr(scope, "body", None)
        if not isinstance(body, list):
            continue
        seen: dict[str, int] = {}
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if node.name in seen:
                yield node.lineno, node.name, seen[node.name]
            else:
                seen[node.name] = node.lineno


def _source_coherence(path: Path, module: str) -> list[Violation]:
    out: list[Violation] = []
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    rel = path.relative_to(ROOT)

    for lineno, name, first in _duplicate_defs(tree):
        out.append(Violation(f"{rel}:{lineno}", f"duplicate definition {name!r}; first defined on line {first}"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            out.append(Violation(f"{rel}:{node.lineno}", "production assert used as executable validation"))
        if isinstance(node, ast.ExceptHandler) and node.type is not None:
            if isinstance(node.type, ast.Name) and node.type.id == "Exception":
                out.append(
                    Violation(
                        f"{rel}:{node.lineno}", "broad Exception handler; catch expected failure types explicitly"
                    )
                )
        if isinstance(node, ast.Assign):
            target_text = " ".join(ast.unparse(t) for t in node.targets)
            if "__class__" in target_text and "sys.modules" in target_text:
                out.append(Violation(f"{rel}:{node.lineno}", "module-class monkeypatching is not allowed"))

    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Store) or len(node.id) <= 24:
            continue
        current = node
        while current in parents and not isinstance(parents[current], (ast.FunctionDef, ast.AsyncFunctionDef)):
            current = parents[current]
        if current in parents:
            out.append(Violation(f"{rel}:{node.lineno}", f"local variable {node.id!r} exceeds 24 characters"))

    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.rstrip() != line:
            out.append(Violation(f"{rel}:{lineno}", "trailing whitespace"))
        for pattern in HISTORY_TERMS:
            if pattern.search(line):
                out.append(Violation(f"{rel}:{lineno}", "development-history terminology in maintained source"))
                break
    return out


def _docs_coherence() -> list[Violation]:
    out: list[Violation] = []
    roots = [ROOT / "docs", ROOT / "examples"]
    for base in roots:
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".md", ".rst", ".py"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if line.rstrip() != line:
                    out.append(Violation(f"{path.relative_to(ROOT)}:{lineno}", "trailing whitespace"))
                for pattern in HISTORY_TERMS:
                    if pattern.search(line):
                        out.append(
                            Violation(
                                f"{path.relative_to(ROOT)}:{lineno}",
                                "development-history terminology in maintained documentation/example",
                            )
                        )
                        break
    readme = ROOT / "README.md"
    if readme.exists():
        for match in re.finditer(r"\[[^\]]+\]\((?!https?://|#)([^)]+)\)", readme.read_text(encoding="utf-8")):
            target = match.group(1)
            if target.startswith(("docs/", "./docs/")):
                line = readme.read_text(encoding="utf-8")[: match.start()].count("\n") + 1
                out.append(
                    Violation(
                        f"README.md:{line}",
                        "README documentation links must use absolute GitHub URLs for PyPI rendering",
                    )
                )
    return out


def audit_all() -> list[Violation]:
    out: list[Violation] = []
    ownership = json.loads((DOC / "module_ownership.json").read_text())
    current = {_module(path): path for path in PKG.rglob("*.py") if "__pycache__" not in path.parts}

    for name, path in current.items():
        if name not in ownership:
            out.append(
                Violation(
                    str(path.relative_to(ROOT)),
                    "unclassified production module; regenerate and classify module ownership",
                )
            )
    for name, record in ownership.items():
        if name not in current:
            out.append(Violation(name, "ownership manifest references a missing module"))
        elif record.get("status") not in VALID_OWNERS:
            out.append(Violation(name, f"invalid ownership status {record.get('status')!r}"))

    for layer, forbidden in [
        ("semantics", ("tensoratlas.normalization", "tensoratlas.realizations")),
        ("normalization", ("tensoratlas.realizations",)),
    ]:
        root = PKG / layer
        for path in root.rglob("*.py") if root.exists() else ():
            for lineno, module in _imports(path):
                if any(module == blocked or module.startswith(blocked + ".") for blocked in forbidden):
                    out.append(Violation(f"{path.relative_to(ROOT)}:{lineno}", f"{layer} must not import {module}"))

    for path in PKG.rglob("*.py"):
        if path.relative_to(PKG).parts[:1] == ("api",):
            continue
        for lineno, module in _imports(path):
            if module == "tensoratlas.api" or module.startswith("tensoratlas.api."):
                out.append(
                    Violation(
                        f"{path.relative_to(ROOT)}:{lineno}",
                        "internal code must depend on canonical modules, not tensoratlas.api",
                    )
                )

    compat = json.loads((DOC / "compatibility_manifest.json").read_text())
    for name, item in compat.items():
        if item.get("status") == "deprecated" and item.get("pure_shim"):
            record = ownership.get(name)
            path = ROOT / record["path"] if record else None
            if path and path.exists():
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        out.append(
                            Violation(
                                f"{path.relative_to(ROOT)}:{node.lineno}",
                                f"deprecated pure compatibility shim defines implementation {node.name}",
                            )
                        )

    subsystems = json.loads((DOC / "subsystem_ownership.json").read_text())
    for name, item in subsystems.items():
        if not item.get("parity_tests"):
            out.append(Violation(name, "subsystem lacks parity tests"))
        if item.get("status") not in {"transitional", "pipeline_native", "complete"}:
            out.append(Violation(name, "invalid subsystem ownership status"))
        if item.get("legacy_is_shim") and item.get("legacy_status") not in {"deprecated", "removed"}:
            out.append(Violation(name, "legacy shim must be deprecated or removed"))

    for module, path in current.items():
        out.extend(_source_coherence(path, module))
    out.extend(_docs_coherence())
    return out


def main() -> int:
    violations = audit_all()
    if violations:
        print("TensorAtlas architecture audit failed:")
        for item in violations:
            print("  - " + item.format())
        return 1
    print("TensorAtlas architecture audit passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
