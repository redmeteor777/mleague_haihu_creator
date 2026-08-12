from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .tile_classifier import TilePrediction


_DISPLAY_TILE = {
    **{10 + rank: f"{rank}m" for rank in range(1, 10)},
    **{20 + rank: f"{rank}p" for rank in range(1, 10)},
    **{30 + rank: f"{rank}s" for rank in range(1, 10)},
    41: "東",
    42: "南",
    43: "西",
    44: "北",
    45: "白",
    46: "發",
    47: "中",
    51: "0m",
    52: "0p",
    53: "0s",
}


class PredictionDiagnosticRecorder:
    """Save the exact RGB array passed to a tile classifier."""

    def __init__(self, classifier: Any, output_dir: str | Path) -> None:
        self.classifier = classifier
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        existing = list(self.output_dir.glob("*.png"))
        if existing:
            raise FileExistsError(
                f"prediction diagnostic directory contains {len(existing)} PNG files"
            )
        self.context: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []

    def set_prediction_context(self, value: Mapping[str, Any]) -> None:
        self.context = dict(value)

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        predictions = list(self.classifier.predict(rgb, limit=limit))
        sample_id = len(self.records) + 1
        labels = [
            _DISPLAY_TILE.get(int(value.code), str(value.code))
            for value in predictions[:3]
        ]
        suffix = "".join(labels) if labels else "no_prediction"
        filename = f"{sample_id:06d}_{suffix}.png"
        path = self.output_dir / filename
        contiguous = np.ascontiguousarray(rgb)
        Image.fromarray(contiguous).save(path)
        self.records.append(
            {
                "sampleId": sample_id,
                "image": filename,
                "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
                "width": int(contiguous.shape[1]),
                "height": int(contiguous.shape[0]),
                **self.context,
                "predictions": [
                    {
                        "rank": rank,
                        "tile": int(value.code),
                        "label": _DISPLAY_TILE.get(
                            int(value.code), str(value.code)
                        ),
                        "score": round(float(value.score), 8),
                    }
                    for rank, value in enumerate(predictions[:3], start=1)
                ],
                "manualGroundTruth": None,
                "manualDisposition": None,
                "usedToModifyAutomaticOutput": False,
            }
        )
        return predictions

    def finalize(self) -> dict[str, Any]:
        manifest = self.output_dir / "predictions.jsonl"
        temporary = manifest.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for record in self.records:
                handle.write(
                    json.dumps(
                        record, ensure_ascii=False, separators=(",", ":")
                    )
                    + "\n"
                )
        temporary.replace(manifest)
        summary = {
            "schemaVersion": 1,
            "artifactType": "tile_prediction_diagnostics",
            "imageDirectory": str(self.output_dir),
            "predictionCount": len(self.records),
            "manifest": str(manifest),
            "exactClassifierInputSaved": True,
            "manualReviewRequiredForAccuracy": True,
            "usedAsRecognitionInput": False,
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary
