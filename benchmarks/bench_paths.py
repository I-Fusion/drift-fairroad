"""Shared path bootstrap for benchmark entrypoints.

Import this module before ``acfl`` or other repo-local packages::

    import bench_paths  # noqa: F401
    from bench_paths import ACFL_ROOT, BENCH_DIR, DRIFT_ROOT

Importing has a side effect: repo root and ``benchmarks/`` are prepended to
``sys.path`` so ``python benchmarks/<script>.py`` works from any cwd.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

BENCH_DIR = Path(__file__).resolve().parent


def resolve_repo_roots(start: Path | None = None) -> Tuple[Path, Path]:
    """Return ``(acfl_root, drift_root)``.

    Supports scripts living at repo root or under ``benchmarks/``, and a nested
    ``drift-fairroad/`` checkout layout used by some hosts.
    """
    start = (start or BENCH_DIR).resolve()
    root = start
    for _ in range(6):
        if (root / "fl-time-series").is_dir():
            return root, root
        nested = root / "drift-fairroad"
        if (nested / "fl-time-series").is_dir():
            return root, nested
        parent = root.parent
        if parent == root:
            break
        root = parent
    if start.name == "benchmarks":
        parent = start.parent
        if (parent / "fl-time-series").is_dir():
            return parent, parent
    return start, start


ACFL_ROOT, DRIFT_ROOT = resolve_repo_roots()


def ensure_sys_path() -> Path:
    """Prepend repo + benchmarks dirs to ``sys.path`` (idempotent)."""
    for p in (ACFL_ROOT, DRIFT_ROOT, BENCH_DIR):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    return ACFL_ROOT


ensure_sys_path()
