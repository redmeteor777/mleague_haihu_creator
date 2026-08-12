from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from compare_hierarchical_hand_band_models import (  # noqa: E402
    _route,
    predict_legacy_hierarchy,
)
import pytest


class FakeModel:
    def __init__(self, probabilities: dict[str, float]) -> None:
        self.classes_ = np.asarray(tuple(probabilities))
        self.values = np.asarray(tuple(probabilities.values()), dtype=np.float64)

    def predict_proba(self, _: np.ndarray) -> np.ndarray:
        return self.values.reshape(1, -1)


def test_legacy_reduced_path_uses_one_broad_feature_for_all_stages() -> None:
    artifact = {
        "qualityModel": FakeModel(
            {"exclude": 0.01, "not_a_hand": 0.01, "valid_hand": 0.98}
        ),
        "lengthModel": FakeModel({"count_13_14": 0.02, "reduced_hand": 0.98}),
        "reducedModel": FakeModel(
            {"count_10_11": 0.96, "count_4_5": 0.02, "count_7_8": 0.02}
        ),
    }
    result = predict_legacy_hierarchy(artifact, np.zeros(4, dtype=np.float32))
    assert result["predictedBand"] == "count_10_11"
    assert result["pathConfidence"] == 0.96


def test_route_separates_high_confidence_and_unresolved() -> None:
    assert _route({"predictedBand": "count_4_5", "pathConfidence": 0.95}) == (
        "high_confidence",
        "count_4_5",
    )


def test_compare_rejects_nonpositive_worker_count(tmp_path: Path) -> None:
    from compare_hierarchical_hand_band_models import compare_models

    with pytest.raises(ValueError, match="workers must be positive"):
        compare_models(
            input_dir=tmp_path,
            output_root=tmp_path / "out",
            existing_model_path=tmp_path / "old.joblib",
            guarded_model_path=tmp_path / "new.joblib",
            workers=0,
        )
    assert _route({"predictedBand": None, "pathConfidence": None}) == (
        "needs_review",
        "unresolved",
    )
