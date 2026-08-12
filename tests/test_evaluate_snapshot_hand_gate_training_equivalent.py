from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import evaluate_snapshot_hand_gate_training_equivalent as target


def test_uses_training_equivalent_preprocessing_chain(
    tmp_path: Path, monkeypatch
) -> None:
    video = tmp_path / "video.mp4"
    model = tmp_path / "model.joblib"
    frame = tmp_path / "frame_000001.jpg"
    video.write_bytes(b"video")
    model.write_bytes(b"model")
    Image.new("RGB", (480, 270), "white").save(frame, quality=95)

    calls: list[tuple[str, object]] = []
    observation = SimpleNamespace(image_path=frame)
    shot = SimpleNamespace(
        shot_id="hand-shot-0001",
        start_seconds=0.0,
        end_seconds=0.0,
        recognition_frames=(observation,),
    )
    model_input = object()

    monkeypatch.setattr(target, "_load_artifact", lambda path: "artifact")
    monkeypatch.setattr(
        target,
        "_extract_one_fps",
        lambda path, output: calls.append(("extract", (path, output))) or (frame,),
    )
    monkeypatch.setattr(
        target,
        "observe_hand_frame",
        lambda path, **kwargs: calls.append(("observe", (path, kwargs)))
        or observation,
    )
    monkeypatch.setattr(
        target,
        "segment_hand_shots",
        lambda values: calls.append(("segment", tuple(values))) or (shot,),
    )
    monkeypatch.setattr(
        target,
        "build_hand_band_model_input_from_path",
        lambda path: calls.append(("build_model_input", path)) or model_input,
    )
    monkeypatch.setattr(
        target,
        "predict_hierarchy",
        lambda artifact, value: {
            "predictedBand": "count_13_14",
            "qualityClass": "usable",
            "qualityConfidence": 0.99,
            "bandConfidence": 0.99,
        },
    )
    monkeypatch.setattr(
        target,
        "_extract_frame_candidates",
        lambda *args, **kwargs: ("no_candidate", None),
    )

    payload = target.evaluate_training_equivalent_video(
        video=video,
        model_path=model,
        output_root=tmp_path / "output",
    )

    assert [name for name, _ in calls] == [
        "extract",
        "observe",
        "segment",
        "build_model_input",
    ]
    observe_kwargs = calls[1][1][1]
    assert observe_kwargs["minimum_score"] == target.OBSERVATION_MINIMUM_SCORE
    assert calls[3][1] == frame
    assert payload["preprocessing"]["width"] == 480
    assert payload["preprocessing"]["representativePolicy"] == (
        "first_recognition_frame"
    )
    assert payload["counts"]["shotCount"] == 1
