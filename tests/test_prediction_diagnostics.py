import json

import numpy as np
from PIL import Image

from mleague_haihu_creator.prediction_diagnostics import (
    PredictionDiagnosticRecorder,
)
from mleague_haihu_creator.tile_classifier import TilePrediction


class _Classifier:
    def predict(self, rgb, *, limit=3):
        return [
            TilePrediction(13, 0.70),
            TilePrediction(11, 0.20),
            TilePrediction(12, 0.10),
        ][:limit]


def test_recorder_saves_exact_prediction_input_and_top3_in_filename(
    tmp_path,
) -> None:
    recorder = PredictionDiagnosticRecorder(_Classifier(), tmp_path)
    recorder.set_prediction_context(
        {
            "observationRef": "shot-1",
            "sourceFrame": "frame.jpg",
            "visibleTileCountHypothesis": 14,
            "tilePosition": 2,
        }
    )
    rgb = np.arange(24 * 12 * 3, dtype=np.uint8).reshape(24, 12, 3)

    recorder.predict(rgb, limit=3)
    summary = recorder.finalize()

    image_path = tmp_path / "000001_3m1m2m.png"
    assert image_path.is_file()
    with Image.open(image_path) as image:
        assert np.array_equal(np.asarray(image.convert("RGB")), rgb)
    record = json.loads(
        (tmp_path / "predictions.jsonl").read_text(encoding="utf-8")
    )
    assert record["sampleId"] == 1
    assert record["observationRef"] == "shot-1"
    assert record["tilePosition"] == 2
    assert [value["label"] for value in record["predictions"]] == [
        "3m",
        "1m",
        "2m",
    ]
    assert summary["exactClassifierInputSaved"] is True
    assert summary["usedAsRecognitionInput"] is False
