#!/usr/bin/env python3
"""Generate the exhaustive TensorAtlas source-module ownership manifest."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "tensoratlas"
OUT = ROOT / "docs" / "developer" / "module_ownership.json"


def dotted(path: Path) -> str:
    rel = path.relative_to(ROOT / "src").with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def classify(name: str) -> str:
    if name == "tensoratlas.algebraic":
        return "public_api"
    if name.startswith("tensoratlas.algebraic."):
        return "semantics"
    if name.startswith("tensoratlas.semantics"):
        return "semantics"
    if name.startswith("tensoratlas.normalization"):
        return "normalization"
    if name.startswith("tensoratlas.realizations"):
        return "realizations"
    if name.startswith("tensoratlas.api") or name in {"tensoratlas", "tensoratlas.public_api"}:
        return "public_api"
    if name.startswith("tensoratlas.tensor_valued_forms"):
        return "compatibility"
    if name.startswith("tensoratlas._internal"):
        return "internal"
    if name in {"tensoratlas.layers", "tensoratlas.pipeline"}:
        return "pipeline"
    if name == "tensoratlas._compat":
        return "compatibility_infrastructure"
    return "transitional_implementation"


def main() -> int:
    data = {}
    for path in sorted(PKG.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        name = dotted(path)
        if not name:
            continue
        data[name] = {"status": classify(name), "path": str(path.relative_to(ROOT))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(data)} module ownership records to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
