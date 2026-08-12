from __future__ import annotations

import json
import sys
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from split_predictions_by_confidence import (  # noqa: E402
    is_high_confidence,
    split_predictions,
)


def _record(path: Path, band: str, probability: float) -> dict[str, object]:
    probabilities = {
        "count_13_14": probability,
        "count_10_11": 0.0,
        "count_7_8": 0.0,
        "count_4_5": 0.0,
        "count_1_2": 0.0,
        "not_a_hand": 0.0,
        "exclude": 0.0,
    }
    probabilities[band] = probability
    return {"predictedBand": band, "probabilities": probabilities, "outputImage": str(path)}


def test_high_confidence_rule_uses_predicted_class_and_inclusive_threshold(
    tmp_path: Path,
) -> None:
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    assert is_high_confidence(_record(image, "count_13_14", 0.95))
    assert not is_high_confidence(_record(image, "count_13_14", 0.949999))
    assert is_high_confidence(_record(image, "count_10_11", 0.99))
    assert is_high_confidence(_record(image, "exclude", 0.95))
    assert not is_high_confidence(_record(image, "exclude", 0.90))


def test_split_uses_output_image_and_writes_expected_folders(tmp_path: Path) -> None:
    batch_root = tmp_path / "batch"
    source_dir = tmp_path / "arbitrary_sources"
    source_dir.mkdir()
    high = source_dir / "high.jpg"
    review = source_dir / "review.jpg"
    high.write_bytes(b"high")
    review.write_bytes(b"review")
    prediction_dir = batch_root / "_raw" / "video-a"
    prediction_dir.mkdir(parents=True)
    records = [
        _record(high, "count_13_14", 0.98),
        _record(review, "count_7_8", 0.90),
    ]
    (prediction_dir / "predictions.json").write_text(
        json.dumps({"records": records}), encoding="utf-8"
    )

    summary = split_predictions(batch_root=batch_root)

    assert (batch_root / "high_confidence/count_13_14/high.jpg").read_bytes() == b"high"
    assert (batch_root / "needs_review/count_7_8/review.jpg").read_bytes() == b"review"
    assert summary["highConfidenceCount"] == 1
    assert summary["needsReviewCount"] == 1
