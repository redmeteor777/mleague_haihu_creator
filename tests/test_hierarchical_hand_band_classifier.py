from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from train_hierarchical_hand_band_classifier import (  # noqa: E402
    TRAINING_FOLDER_TO_BASE_CLASS,
    length_label,
    quality_label,
    train_hierarchical_classifier,
)
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from mleague_haihu_creator.hand_band import (  # noqa: E402
    HIERARCHICAL_ARTIFACT_TYPE,
    HIERARCHICAL_SCHEMA_VERSION,
    LENGTH_FEATURE_ID,
    QUALITY_FEATURE_ID,
    HandBandModelInput,
    predict_hierarchy,
)


class FakeModel:
    def __init__(self, probabilities: dict[str, float]) -> None:
        self.classes_ = np.asarray(tuple(probabilities))
        self._values = np.asarray(tuple(probabilities.values()))

    def predict_proba(self, _: np.ndarray) -> np.ndarray:
        return self._values.reshape(1, -1)


def _artifact(
    *,
    quality: dict[str, float],
    length: dict[str, float],
    reduced: dict[str, float],
) -> dict[str, object]:
    return {
        "schemaVersion": HIERARCHICAL_SCHEMA_VERSION,
        "artifactType": HIERARCHICAL_ARTIFACT_TYPE,
        "featureContract": {
            "qualityFeatureId": QUALITY_FEATURE_ID,
            "lengthFeatureId": LENGTH_FEATURE_ID,
        },
        "qualityClasses": ["valid_hand", "not_a_hand", "exclude"],
        "lengthClasses": ["count_13_14", "reduced_hand"],
        "reducedClasses": ["count_10_11", "count_7_8", "count_4_5"],
        "qualityModel": FakeModel(quality),
        "lengthModel": FakeModel(length),
        "reducedModel": FakeModel(reduced),
    }


def _input(*, length: bool = True) -> HandBandModelInput:
    return HandBandModelInput(
        quality_row_rgb=np.zeros((2, 2, 3), dtype=np.uint8),
        quality_feature=np.zeros(2),
        length_row_rgb=(np.zeros((2, 2, 3), dtype=np.uint8) if length else None),
        length_feature=(np.zeros(2) if length else None),
        length_geometry_score=(50.0 if length else None),
    )


def test_training_label_mappings() -> None:
    assert quality_label("count_13_14") == "valid_hand"
    assert quality_label("count_4_5") == "valid_hand"
    assert quality_label("exclude") == "exclude"
    assert length_label("count_13_14") == "count_13_14"
    assert length_label("count_4_5") == "reduced_hand"


def test_angle_suffixed_training_folders_merge_into_shared_base_classes() -> None:
    assert TRAINING_FOLDER_TO_BASE_CLASS["count_13_14_a"] == "count_13_14"
    assert TRAINING_FOLDER_TO_BASE_CLASS["count_13_14_b"] == "count_13_14"
    assert TRAINING_FOLDER_TO_BASE_CLASS["exclude_a"] == "exclude"
    assert TRAINING_FOLDER_TO_BASE_CLASS["exclude_b"] == "exclude"
    assert TRAINING_FOLDER_TO_BASE_CLASS["not_a_hand"] == "not_a_hand"


def test_quality_terminal_class_stops_the_path() -> None:
    result = predict_hierarchy(
        _artifact(
            quality={"valid_hand": 0.03, "not_a_hand": 0.02, "exclude": 0.95},
            length={"count_13_14": 0.5, "reduced_hand": 0.5},
            reduced={"count_10_11": 0.4, "count_7_8": 0.3, "count_4_5": 0.3},
        ),
        _input(),
    )
    assert result["predictedBand"] == "exclude"
    assert result["pathConfidence"] == 0.95
    assert "length" not in result["stages"]


def test_full_hand_path_uses_minimum_selected_probability() -> None:
    result = predict_hierarchy(
        _artifact(
            quality={"valid_hand": 0.98, "not_a_hand": 0.01, "exclude": 0.01},
            length={"count_13_14": 0.96, "reduced_hand": 0.04},
            reduced={"count_10_11": 0.4, "count_7_8": 0.3, "count_4_5": 0.3},
        ),
        _input(),
    )
    assert result["predictedBand"] == "count_13_14"
    assert result["pathConfidence"] == 0.96


def test_reduced_hand_path_uses_all_three_stages() -> None:
    result = predict_hierarchy(
        _artifact(
            quality={"valid_hand": 0.99, "not_a_hand": 0.005, "exclude": 0.005},
            length={"count_13_14": 0.02, "reduced_hand": 0.98},
            reduced={"count_10_11": 0.02, "count_7_8": 0.02, "count_4_5": 0.96},
        ),
        _input(),
    )
    assert result["predictedBand"] == "count_4_5"
    assert result["pathConfidence"] == 0.96
    assert result["selectedStageProbabilities"] == [0.99, 0.98, 0.96]


def test_missing_length_row_is_review_not_a_count_prediction() -> None:
    result = predict_hierarchy(
        _artifact(
            quality={"valid_hand": 0.99, "not_a_hand": 0.005, "exclude": 0.005},
            length={"count_13_14": 0.9, "reduced_hand": 0.1},
            reduced={"count_10_11": 0.4, "count_7_8": 0.3, "count_4_5": 0.3},
        ),
        _input(length=False),
    )
    assert result["status"] == "needs_review"
    assert result["predictedBand"] is None
    assert result["reason"] == "length_row_not_found"


def test_training_rejects_nonpositive_worker_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="workers must be positive"):
        train_hierarchical_classifier(
            training_root=tmp_path,
            output_path=tmp_path / "model.joblib",
            workers=0,
        )
