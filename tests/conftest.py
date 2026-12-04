"""Shared pytest path bootstrap for flat and nested checkouts."""
from __future__ import annotations

import os
import sys

ACFL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_FL_TS_CANDIDATES = (
    os.path.join(ACFL_ROOT, "fl-time-series"),
    os.path.join(ACFL_ROOT, "drift-fairroad", "fl-time-series"),
)
FL_TS_DIR = next((p for p in _FL_TS_CANDIDATES if os.path.isdir(p)), None)

for _p in (ACFL_ROOT, FL_TS_DIR):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)
