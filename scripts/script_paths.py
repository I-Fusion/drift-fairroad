"""Shared path bootstrap for scripts/ entrypoints.

Import before repo-local modules (``acfl``, ``config_*``, etc.)::

    import script_paths  # noqa: F401
    from script_paths import ACFL_ROOT, DRIFT_ROOT, FL_TS_DIR
"""
from __future__ import annotations

import os
import sys
from typing import Tuple


def resolve_repo_roots(here: str | None = None) -> Tuple[str, str]:
    """Return ``(acfl_root, drift_root)`` for flat or nested checkouts."""
    start = os.path.dirname(os.path.abspath(here or __file__))
    root = start
    for _ in range(6):
        if os.path.isdir(os.path.join(root, "fl-time-series")):
            return root, root
        nested = os.path.join(root, "drift-fairroad")
        if os.path.isdir(os.path.join(nested, "fl-time-series")):
            return root, nested
        parent = os.path.dirname(root)
        if parent == root:
            break
        root = parent
    if os.path.basename(start) == "scripts":
        parent = os.path.dirname(start)
        if os.path.isdir(os.path.join(parent, "fl-time-series")):
            return parent, parent
    return start, start


ACFL_ROOT, DRIFT_ROOT = resolve_repo_roots()
FL_TS_DIR = os.path.join(DRIFT_ROOT, "fl-time-series")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_sys_path() -> str:
    for path in (ACFL_ROOT, DRIFT_ROOT, FL_TS_DIR, SCRIPTS_DIR):
        if path and path not in sys.path:
            sys.path.insert(0, path)
    return ACFL_ROOT


ensure_sys_path()
