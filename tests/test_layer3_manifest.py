"""Tests for Layer 3 network attack manifest lookup."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from acfl.layer3_manifest import (
    load_network_attack_types,
    network_attack_from_mission_path,
)


@pytest.fixture
def sitl_manifest_root(tmp_path: Path) -> Path:
    """Minimal flat-checkout layout for ``load_network_attack_types``."""
    (tmp_path / "fl-time-series").mkdir()
    sitl = tmp_path / "data" / "sitl_dataset"
    fl = sitl / "fl"
    fl.mkdir(parents=True)

    (sitl / "manifest.json").write_text(
        json.dumps(
            {
                "drones": [
                    {"drone": "drone_010", "attack": "waypoint"},
                    {"drone": "drone_011", "attack": "gps"},
                    {"drone": "drone_016", "attack": "none"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (fl / "agent_mission_manifest.json").write_text(
        json.dumps(
            {
                "agents": 3,
                "missions": [
                    {
                        "drone": "drone_010",
                        "mission_file": "packets/agent_000/mission_drone_010.csv",
                    },
                    {
                        "drone": "drone_011",
                        "mission_file": "packets/agent_001/mission_drone_011.csv",
                    },
                    {
                        "drone": "drone_016",
                        "mission_file": "packets/agent_002/mission_drone_016.csv",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


class TestLayer3Manifest:
    def test_loads_eval_mission_attack_types(self, sitl_manifest_root: Path):
        types = load_network_attack_types(str(sitl_manifest_root))
        assert types.get("mission_drone_010.csv") == "waypoint"
        assert types.get("mission_drone_011.csv") == "gps"
        assert types.get("mission_drone_016.csv") == "none"

    def test_resolves_from_full_path(self, sitl_manifest_root: Path):
        types = load_network_attack_types(str(sitl_manifest_root))
        path = "drift-fairroad/data/sitl_dataset/fl/packets/agent_001/mission_drone_011.csv"
        assert network_attack_from_mission_path(path, types) == "gps"

    def test_unknown_without_manifest_entry(self):
        assert network_attack_from_mission_path("mission_drone_999.csv", {}) == "unknown"
