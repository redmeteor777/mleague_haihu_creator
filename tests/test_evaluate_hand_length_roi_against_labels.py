from __future__ import annotations

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate_hand_length_roi_against_labels import infer_count_from_rectified_aspect


@pytest.mark.parametrize(
    ("count", "expected"),
    ((14, 14), (11, 11), (8, 8), (5, 5)),
)
def test_infer_count_from_rectified_aspect(count: int, expected: int) -> None:
    inferred, residual = infer_count_from_rectified_aspect(
        round(count * 0.64 * 100), 100
    )
    assert inferred == expected
    assert residual < 0.01
