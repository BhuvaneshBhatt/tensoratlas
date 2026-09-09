"""TensorAtlas developer and release architecture checks."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_GENERATED_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints", "__MACOSX__"}
_GENERATED_FILES = {".DS_Store"}


def _root():
    return Path(__file__).resolve().parents[2]


def _clean_generated(root: Path) -> None:
    for p in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if p.is_dir() and p.name in _GENERATED_DIRS:
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file() and (p.name in _GENERATED_FILES or p.suffix in {".pyc", ".pyo"}):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", action="store_true")
    ns = ap.parse_args(argv)
    root = _root()
    sys.path.insert(0, str(root))
    from tools.architecture_audit import audit_all

    violations = audit_all()
    if violations:
        for item in violations:
            print(item.format())
        return 1
    matrix = json.loads((root / "docs/developer/subsystem_ownership.json").read_text())
    print("TensorAtlas architecture audit passed.")
    print("Subsystem ownership: " + ", ".join(f"{k}={v['status']}" for k, v in matrix.items()))
    if ns.release:
        _clean_generated(root)
        if subprocess.run([sys.executable, "tools/release_audit.py"], cwd=root).returncode:
            return 1
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    tests = [
        "tests/architecture_contract/test_pipeline_parity.py",
        "tests/architecture_contract/test_separation_smoke.py",
    ]
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *tests, "-q"]
    if subprocess.run(cmd, cwd=root, env=env).returncode:
        return 1
    print("TensorAtlas devcheck passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
