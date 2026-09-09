from __future__ import annotations

import json
from pathlib import Path

import sympy as sp


def test_full_public_pipeline_smoke():
    from tensoratlas.api.normalization import normalize_expression
    from tensoratlas.api.pipeline import TensorPipeline
    from tensoratlas.api.realizations import RealizationContext, realize_components
    from tensoratlas.api.semantics import tensor_valued_form_head

    semantic = tensor_valued_form_head("F", 2, (-1, -1))
    normalized = normalize_expression(semantic)
    realized = realize_components(
        semantic, {(0, 1): sp.Symbol("F01")}, variance=(-1, -1), metadata={"backend": "sympy"}
    )
    context = RealizationContext().with_realization(semantic, realized)
    pipeline = TensorPipeline(semantic).normalize().with_context(context)
    plan = pipeline.plan()
    assert plan.subsystem == "tensor_valued_forms"
    assert pipeline.compile_to_components() == realized.components
    assert normalized.expression is semantic


def test_ownership_manifest_is_exhaustive():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / "docs/developer/module_ownership.json").read_text())
    current = set()
    for p in (root / "src/tensoratlas").rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(root / "src").with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        current.add(".".join(parts))
    assert current == set(manifest)


def test_stage2_form_compatibility_modules_are_pure_shims_and_warn():
    import ast
    import importlib
    import warnings

    root = Path(__file__).resolve().parents[2]
    for rel in (
        "src/tensoratlas/tensor_valued_forms/__init__.py",
        "src/tensoratlas/tensor_valued_forms/valued.py",
        "src/tensoratlas/tensor_valued_forms/cartan.py",
    ):
        tree = ast.parse((root / rel).read_text())
        assert not any(isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for n in tree.body)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mod = importlib.import_module("tensoratlas.tensor_valued_forms")
        importlib.reload(mod)
    assert any(issubclass(x.category, DeprecationWarning) for x in caught)
