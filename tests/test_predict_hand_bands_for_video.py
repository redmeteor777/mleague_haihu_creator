from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import predict_hand_bands_for_video as subject  # noqa: E402
from train_hand_band_classifier import BAND_CLASSES  # noqa: E402


def test_predict_shots_creates_all_seven_folders_and_fixed_probability_shape(
    tmp_path: Path, monkeypatch
) -> None:
    frames = tuple(tmp_path / f"frame_{index:02d}.jpg" for index in range(2))
    for path in frames:
        path.write_bytes(b"image")
    observations = [
        SimpleNamespace(image_path=path, frame_index=index)
        for index, path in enumerate(frames)
    ]
    shot = SimpleNamespace(
        start_seconds=0.0,
        end_seconds=1.0,
        recognition_frames=(observations[0],),
    )
    monkeypatch.setattr(
        subject,
        "observe_hand_frame",
        lambda path, frame_index, timestamp_seconds, minimum_score: observations[
            frame_index
        ],
    )
    monkeypatch.setattr(subject, "segment_hand_shots", lambda values: [shot])
    monkeypatch.setattr(subject, "detected_row_rgb", lambda path: np.zeros((8, 24, 3)))
    monkeypatch.setattr(subject, "row_feature", lambda row: np.zeros(4))
    monkeypatch.setattr(
        subject,
        "predict_probabilities",
        lambda artifact, feature: {
            band: (0.8 if band == "count_13_14" else 0.05)
            if band != "count_1_2"
            else 0.0
            for band in BAND_CLASSES
        },
    )

    output = tmp_path / "predictions"
    result = subject.predict_shots(
        frame_paths=frames, artifact={"model": object()}, output_root=output
    )

    assert all((output / band).is_dir() for band in BAND_CLASSES)
    assert result["shotCount"] == 1
    assert result["bandCounts"]["count_13_14"] == 1
    assert result["bandCounts"]["count_1_2"] == 0
    assert result["records"][0]["probabilities"]["count_1_2"] == 0.0
