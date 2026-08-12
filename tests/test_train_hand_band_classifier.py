from __future__ import annotations

import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from train_hand_band_classifier import (  # noqa: E402
    BAND_CLASSES,
    TRAINING_BANDS,
    predict_probabilities,
    row_feature,
    train_hand_band_classifier,
)


def _training_image(class_index: int, sample_index: int) -> np.ndarray:
    image = np.zeros((270, 480, 3), dtype=np.uint8)
    left, top, right, bottom = 90, 100, 390, 165
    image[top:bottom, left:right] = 170 + class_index * 15
    for stripe in range(class_index + 1):
        x = left + 15 + stripe * 35 + sample_index
        cv2.line(image, (x, top + 5), (x, bottom - 5), (20, 20, 20), 5)
    return image


def test_six_class_training_keeps_empty_count_1_2_structure(tmp_path: Path) -> None:
    training_root = tmp_path / "labels"
    for class_index, band in enumerate(TRAINING_BANDS):
        folder = training_root / band
        folder.mkdir(parents=True)
        for sample_index in range(6):
            Image.fromarray(_training_image(class_index, sample_index)).save(
                folder / f"sample_{sample_index:02d}.png"
            )
    (training_root / "count_1_2").mkdir()
    output = tmp_path / "model.joblib"
    artifact = train_hand_band_classifier(
        training_root=training_root, output_path=output
    )
    loaded = joblib.load(output)

    assert artifact["sampleCount"] == 36
    assert artifact["sampleCounts"]["count_1_2"] == 0
    assert tuple(loaded["classes"]) == BAND_CLASSES
    assert len(loaded["model"].classes_) == 6
    feature = row_feature(_training_image(0, 0)[100:165, 90:390])
    probabilities = predict_probabilities(loaded, feature)
    assert tuple(probabilities) == BAND_CLASSES
    assert probabilities["count_1_2"] == 0.0
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6
