import json
from pathlib import Path
from types import SimpleNamespace

import tools.build_hand_label_material as module


def test_builds_fixed_labels_and_summary_from_existing_frames(
    tmp_path, monkeypatch
) -> None:
    repository = tmp_path / "repo"
    keyframes = repository / "keyframes"
    uniform = repository / "uniform"
    keyframes.mkdir(parents=True)
    uniform.mkdir(parents=True)
    for directory in (keyframes, uniform):
        for number in range(1, 4):
            (directory / f"frame_{number:04d}.jpg").write_bytes(b"frame")

    monkeypatch.setattr(
        module,
        "VIDEO_INPUTS",
        (
            module.VideoInput(
                "east1_full_sample",
                Path("keyframes"),
                "irregular_keyframe",
                False,
            ),
            module.VideoInput(
                "v1",
                Path("uniform"),
                "uniform_1fps",
                True,
            ),
        ),
    )
    observed_minimum_scores = []

    def fake_observe(path, *, frame_index, timestamp_seconds, minimum_score):
        observed_minimum_scores.append(minimum_score)
        if path.parent == keyframes and path.name == "frame_0002.jpg":
            return None
        if path.parent == uniform and path.name == "frame_0003.jpg":
            return None
        return SimpleNamespace(image_path=path, frame_index=frame_index)

    def fake_segment(observations):
        return [SimpleNamespace(recognition_frames=tuple(observations))]

    trace_calls = []

    def fake_trace(*, observation_ref, frame_paths, expected_tile_counts, output_dir):
        paths = tuple(frame_paths)
        trace_calls.append(
            (observation_ref, paths, tuple(expected_tile_counts), output_dir)
        )
        return {"observationRef": observation_ref}

    monkeypatch.setattr(module, "observe_hand_frame", fake_observe)
    monkeypatch.setattr(module, "segment_hand_shots", fake_segment)
    monkeypatch.setattr(module, "write_hand_extraction_trace", fake_trace)

    output = tmp_path / "material"
    summary = module.build_hand_label_material(
        repository_root=repository,
        output_root=output,
    )

    assert observed_minimum_scores == [20.0] * 6
    assert [value[0] for value in trace_calls] == [
        "east1_full_sample_keyframe-0001",
        "east1_full_sample_keyframe-0002",
        "v1_hand-shot-0001",
    ]
    assert [path.name for path in trace_calls[-1][1]] == [
        "frame_0001.jpg",
        "frame_0002.jpg",
    ]
    assert trace_calls[0][2] == module.VALID_CONCEALED_TILE_COUNTS

    keyframe_label = json.loads(
        (
            output
            / "east1_full_sample"
            / "east1_full_sample_keyframe-0002"
            / "label.json"
        ).read_text(encoding="utf-8")
    )
    assert keyframe_label == {
        "observationRef": "east1_full_sample_keyframe-0002",
        "videoKey": "east1_full_sample",
        "sourceFrames": [str(keyframes / "frame_0003.jpg")],
        "sourceSamplingMethod": "irregular_keyframe",
        "visibleTileCount": None,
        "positionTiles": None,
        "splitValid": None,
    }
    assert summary == {
        "perVideo": {
            "east1_full_sample": {
                "framesScanned": 3,
                "framesRejectedByScoreGate": 1,
                "shotCount": 2,
            },
            "v1": {
                "framesScanned": 3,
                "framesRejectedByScoreGate": 1,
                "shotCount": 1,
            },
        },
        "totalShotCount": 3,
        "totalLabelFileCount": 3,
    }
