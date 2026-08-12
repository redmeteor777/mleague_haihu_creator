from __future__ import annotations

from pathlib import Path
import sys

import pytest


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from evaluate_snapshot_hand_gate import (  # noqa: E402
    choose_count_for_band,
    gate_decision,
)


def test_choose_count_for_band_restricts_geometry_to_predicted_band() -> None:
    count, residual = choose_count_for_band((120, 780), "count_10_11")
    assert count == 10
    assert residual == pytest.approx(0.1)


def test_gate_decision_rejects_exclude_without_count_hypotheses() -> None:
    assert gate_decision({"predictedBand": "exclude"}) == {
        "accepted": False,
        "reason": "exclude",
        "expectedTileCounts": [],
    }


def test_gate_decision_maps_hand_band_to_both_exact_counts() -> None:
    assert gate_decision({"predictedBand": "count_7_8"}) == {
        "accepted": True,
        "reason": "predicted_hand_band",
        "expectedTileCounts": [7, 8],
    }


def test_gate_decision_rejects_unknown_class() -> None:
    with pytest.raises(ValueError, match="unknown predicted band"):
        gate_decision({"predictedBand": "mystery"})
