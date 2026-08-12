from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from mleague_haihu_creator.hand_recognition import (
    aggregate_position_predictions,
    build_hand_candidates,
    retain_candidates_per_visible_count,
    recognize_hand_frames,
    recognize_shot_index,
    write_hand_extraction_trace,
    _align_rectified_rows,
)
from mleague_haihu_creator.tile_classifier import TilePrediction


class _UnusedClassifier:
    def predict(self, rgb, *, limit=3):  # pragma: no cover - extraction is patched
        raise AssertionError("classifier should not be called")


class _ConstantClassifier:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, rgb, *, limit=3):
        self.calls += 1
        return [TilePrediction(11, 0.1)]


def _patch_row_extraction(monkeypatch, score_for_rgb) -> None:
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.detect_row_geometry",
        lambda rgb, **_kwargs: SimpleNamespace(score=score_for_rgb(rgb)),
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.detect_hand_row",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.rectify_hand_row",
        lambda rgb, _geometry: rgb,
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.split_hand_tiles",
        lambda row, count: [row[:, : max(1, row.shape[1] // count)] for _ in range(count)],
    )


def test_extraction_trace_persists_diagnostic_crops(
    tmp_path, monkeypatch
) -> None:
    frame = tmp_path / "frame.png"
    Image.fromarray(np.full((80, 120, 3), 220, dtype=np.uint8)).save(frame)
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.detect_row_geometry",
        lambda *_args, **_kwargs: SimpleNamespace(score=42.5),
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.detect_hand_row",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.rectify_hand_row",
        lambda rgb, _geometry: rgb,
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.split_hand_tiles",
        lambda _row, count: [
            np.full((30, 15, 3), index, dtype=np.uint8)
            for index in range(count)
        ],
    )

    trace = write_hand_extraction_trace(
        observation_ref="shot/1",
        frame_paths=[frame],
        expected_tile_counts=[2],
        output_dir=tmp_path / "diagnostic",
    )

    split = trace["frames"][0]["splits"][0]
    assert trace["usedAsRecognitionInput"] is False
    assert split["status"] == "available"
    assert len(split["tileCrops"]) == 2
    assert all(Path(value).is_file() for value in split["tileCrops"])


def test_low_row_geometry_score_is_excluded_from_recognition_and_trace(
    tmp_path, monkeypatch
) -> None:
    frame = tmp_path / "low.png"
    Image.fromarray(np.full((30, 30, 3), 80, dtype=np.uint8)).save(frame)
    _patch_row_extraction(monkeypatch, lambda _rgb: 39.9)

    result = recognize_hand_frames(
        observation_ref="low-score",
        frame_paths=[frame],
        classifier=_UnusedClassifier(),
        expected_tile_counts=(1,),
        temporal_alignment="independent",
    )
    trace = write_hand_extraction_trace(
        observation_ref="low-score",
        frame_paths=[frame],
        expected_tile_counts=(1,),
        output_dir=tmp_path / "trace",
    )

    assert result.candidates == ()
    assert trace["frames"][0]["rowGeometryDetected"] is False
    assert trace["frames"][0]["splits"] == []


def test_mixed_scores_use_only_frame_meeting_row_geometry_threshold(
    tmp_path, monkeypatch
) -> None:
    low = tmp_path / "low.png"
    high = tmp_path / "high.png"
    Image.fromarray(np.full((30, 30, 3), 20, dtype=np.uint8)).save(low)
    Image.fromarray(np.full((30, 30, 3), 220, dtype=np.uint8)).save(high)
    _patch_row_extraction(
        monkeypatch,
        lambda rgb: 39.0 if float(np.mean(rgb)) < 100.0 else 60.0,
    )
    classifier = _ConstantClassifier()

    result = recognize_hand_frames(
        observation_ref="mixed-scores",
        frame_paths=[low, high],
        classifier=classifier,
        expected_tile_counts=(1,),
        temporal_alignment="independent",
    )

    assert result.status == "inferred"
    assert result.count_support == ((1, 1),)
    assert classifier.calls == 1


def test_all_low_score_frames_produce_needs_review(tmp_path, monkeypatch) -> None:
    frames = []
    for index in range(2):
        frame = tmp_path / f"low-{index}.png"
        Image.fromarray(np.full((30, 30, 3), 80, dtype=np.uint8)).save(frame)
        frames.append(frame)
    _patch_row_extraction(monkeypatch, lambda _rgb: 10.0)

    result = recognize_hand_frames(
        observation_ref="all-low-scores",
        frame_paths=frames,
        classifier=_UnusedClassifier(),
        expected_tile_counts=(1,),
        temporal_alignment="independent",
    )

    assert result.status == "needs_review"
    assert result.count_support == ()
    assert result.review_item is not None
    assert result.review_item.reason_code == "hand_row_not_found"


def test_row_geometry_score_at_threshold_keeps_existing_behavior(
    tmp_path, monkeypatch
) -> None:
    frame = tmp_path / "threshold.png"
    Image.fromarray(np.full((30, 30, 3), 180, dtype=np.uint8)).save(frame)
    _patch_row_extraction(monkeypatch, lambda _rgb: 40.0)
    classifier = _ConstantClassifier()

    result = recognize_hand_frames(
        observation_ref="threshold-score",
        frame_paths=[frame],
        classifier=classifier,
        expected_tile_counts=(1,),
        temporal_alignment="independent",
    )
    trace = write_hand_extraction_trace(
        observation_ref="threshold-score",
        frame_paths=[frame],
        expected_tile_counts=(1,),
        output_dir=tmp_path / "trace",
    )

    assert result.status == "inferred"
    assert result.count_support == ((1, 1),)
    assert classifier.calls == 1
    assert trace["frames"][0]["rowGeometryDetected"] is True
    assert trace["frames"][0]["splits"][0]["status"] == "available"


def test_rectified_rows_keep_stable_frames_and_reject_unstable_frame() -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(80, 250, size=(80, 260, 3), dtype=np.uint8)
    unstable = np.zeros_like(base)

    result = _align_rectified_rows((base, base.copy(), unstable), minimum_score=0.8)

    assert [value[2] for value in result] == [0, 1]


def test_temporal_predictions_use_median_distance_per_position() -> None:
    frames = (
        ((TilePrediction(11, 0.1), TilePrediction(12, 0.4)),),
        ((TilePrediction(11, 0.3), TilePrediction(12, 0.2)),),
        ((TilePrediction(11, 0.2), TilePrediction(12, 0.5)),),
    )

    result = aggregate_position_predictions(frames)

    assert [value.code for value in result[0]] == [11, 12]
    assert result[0][0].score == 0.2
    assert result[0][1].score == 0.4


def test_hand_candidates_prune_more_than_four_normalized_copies() -> None:
    positions = tuple((TilePrediction(11, 0.1),) for _ in range(5))
    assert build_hand_candidates(positions) == ()


def test_global_candidate_limit_reserves_space_for_each_visible_count() -> None:
    by_count = {
        1: build_hand_candidates(
            ((TilePrediction(11, 0.0), TilePrediction(12, 0.1)),), limit=8
        ),
        13: build_hand_candidates(
            tuple((TilePrediction(11 + index % 9, 1.0),) for index in range(13)),
            limit=8,
        ),
    }

    retained = retain_candidates_per_visible_count(by_count, limit=2)

    assert {value.visible_tile_count for value in retained} == {1, 13}


def test_hand_candidate_deduplication_is_order_independent() -> None:
    positions = (
        (TilePrediction(11, 0.1), TilePrediction(12, 0.2)),
        (TilePrediction(12, 0.1), TilePrediction(11, 0.2)),
    )

    result = build_hand_candidates(positions)

    matching = [value for value in result if value.tiles == (11, 12)]
    assert len(matching) == 1
    assert matching[0].log_score == -0.2


def test_recognizer_keeps_variable_count_hypotheses(monkeypatch) -> None:
    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        output = {}
        if 13 in counts:
            frame = tuple(
                (TilePrediction(11 + index % 9, 0.1),)
                for index in range(13)
            )
            output[13] = ([frame, frame], [100.0, 110.0])
        if 14 in counts:
            frame = tuple(
                (TilePrediction(21 + index % 9, 0.2),)
                for index in range(14)
            )
            output[14] = ([frame], [90.0])
        return output

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )

    result = recognize_hand_frames(
        observation_ref="shot-1",
        frame_paths=("one.jpg", "two.jpg"),
        classifier=_UnusedClassifier(),
        expected_tile_counts=(13, 14),
        hand_candidate_limit=8,
    )

    assert {value.visible_tile_count for value in result.candidates} == {13, 14}
    assert result.candidates[0].visible_tile_count == 13
    assert result.count_support == ((13, 2), (14, 1))
    serialized = result.to_dict()["tilePositionCandidates"]
    assert len(serialized["13"]) == 13
    assert serialized["13"][0] == [{"tile": 11, "score": 0.1}]


def test_position_candidates_survive_when_combined_hand_beam_drops_them(
    monkeypatch,
) -> None:
    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        positions = tuple(
            (TilePrediction(11, 0.1), TilePrediction(19, 0.9))
            for _ in range(13)
        )
        return {13: ([positions], [100.0])}

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )

    result = recognize_hand_frames(
        observation_ref="shot-position-evidence",
        frame_paths=("one.jpg",),
        classifier=_UnusedClassifier(),
        expected_tile_counts=(13,),
        hand_candidate_limit=1,
    )

    # The bounded global combination can contain only one hand, while each
    # position still records all classifier alternatives for diagnosis/review.
    assert len(result.candidates) <= 1
    serialized = result.to_dict()["tilePositionCandidates"]["13"]
    assert serialized[0] == [
        {"tile": 11, "score": 0.1},
        {"tile": 19, "score": 0.9},
    ]


def test_close_tile_candidates_create_review(monkeypatch) -> None:
    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        return {
            count: ([tuple(
                (
                    TilePrediction(11 + index % 9, 0.1),
                    TilePrediction(21 + index % 9, 0.1),
                )
                for index in range(count)
            )], [100.0])
            for count in counts
        }

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )

    result = recognize_hand_frames(
        observation_ref="shot-ambiguous",
        frame_paths=("one.jpg",),
        classifier=_UnusedClassifier(),
        expected_tile_counts=(13,),
        hand_candidate_limit=4,
    )

    assert result.status == "needs_review"
    assert result.review_item is not None
    assert result.review_item.reason_code == "ambiguous_hand_recognition"


def test_shot_index_outputs_reconstruct_compatible_fields(monkeypatch, tmp_path) -> None:
    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        return {
            count: ([tuple((TilePrediction(11 + index % 9, 0.1),) for index in range(count))], [100.0])
            for count in counts
        }

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )
    shot_index = {
        "shots": [
            {
                "shotId": "hand-shot-0001",
                "startSeconds": 10.0,
                "endSeconds": 11.0,
                "representative": {"image": "frames/one.jpg"},
                "evidence": [{"image": "frames/one.jpg"}],
                "subjectObservation": {
                    "nameplateColor": "blue",
                    "status": "confirmed",
                    "confidence": 0.9,
                },
            }
        ]
    }

    artifact, reviews = recognize_shot_index(
        shot_index,
        root=tmp_path,
        classifier=_UnusedClassifier(),
        expected_tile_counts=(13,),
        color_to_players={"blue": (2,)},
    )

    observation = artifact["observations"][0]
    assert observation["observationRef"] == "hand-shot-0001"
    assert observation["startSeconds"] == 10.0
    assert observation["handCandidates"][0]["visibleTileCount"] == 13
    assert "13" in observation["verification"]["countBestLogScores"]
    assert observation["subjectCandidates"][0]["player"] == 2
    assert reviews["items"] == []


def test_shot_index_does_not_double_prefix_existing_workdir_relative_path(
    monkeypatch, tmp_path
) -> None:
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"not-read-because-extraction-is-patched")
    captured = []

    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        captured.extend(paths)
        return {
            count: ([tuple((TilePrediction(11 + index % 9, 0.1),) for index in range(count))], [100.0])
            for count in counts
        }

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )
    recognize_shot_index(
        {
            "shots": [
                {
                    "shotId": "shot-path",
                    "representative": {"image": str(image)},
                    "evidence": [{"image": str(image)}],
                }
            ]
        },
        root=tmp_path / "different-root",
        classifier=_UnusedClassifier(),
        expected_tile_counts=(13,),
    )

    assert captured == [image]


def test_shot_index_uses_shared_hand_band_prediction_to_narrow_counts(
    monkeypatch, tmp_path
) -> None:
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"model-input-is-patched")
    captured_counts = []
    sentinel_input = object()

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.build_hand_band_model_input_from_path",
        lambda path: sentinel_input,
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.predict_hierarchy",
        lambda artifact, model_input: {
            "status": "predicted",
            "predictedBand": "count_4_5",
            "pathConfidence": 0.97,
            "stages": {},
        },
    )

    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        captured_counts.append(tuple(counts))
        return {
            count: (
                [
                    tuple(
                        (TilePrediction(11 + index % 9, 0.1),)
                        for index in range(count)
                    )
                ],
                [100.0],
            )
            for count in counts
        }

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )
    artifact, _ = recognize_shot_index(
        {
            "shots": [
                {
                    "shotId": "shot-band",
                    "representative": {"image": str(image)},
                    "evidence": [],
                }
            ]
        },
        root=tmp_path,
        classifier=_UnusedClassifier(),
        hand_band_artifact={"model": "sentinel"},
    )

    assert captured_counts == [(4, 5)]
    assert artifact["observations"][0]["handBandPrediction"]["predictedBand"] == "count_4_5"
    assert artifact["summary"]["recognitionConfig"]["handBandClassifierEnabled"] is True


def test_shot_index_prefers_quality_ordered_recognition_frames(
    monkeypatch, tmp_path
) -> None:
    captured = []

    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        captured.extend(path.name for path in paths)
        return {
            count: ([tuple((TilePrediction(11 + index % 9, 0.1),) for index in range(count))], [100.0])
            for count in counts
        }

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )
    recognize_shot_index(
        {
            "shots": [
                {
                    "shotId": "shot-quality",
                    "representative": {"image": "fallback.jpg"},
                    "evidence": [{"image": "review.jpg"}],
                    "recognitionFrames": [
                        {"image": "best.jpg"},
                        {"image": "second.jpg"},
                        {"image": "best.jpg"},
                    ],
                }
            ]
        },
        root=tmp_path,
        classifier=_UnusedClassifier(),
        expected_tile_counts=(13,),
    )

    assert captured == ["best.jpg", "second.jpg"]


def test_shot_index_forwards_recognition_tuning(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_recognize_hand_frames(**kwargs):
        captured.update(kwargs)
        return recognize_hand_frames(
            observation_ref=kwargs["observation_ref"],
            frame_paths=kwargs["frame_paths"],
            classifier=kwargs["classifier"],
            expected_tile_counts=kwargs["expected_tile_counts"],
            subject_candidates=kwargs["subject_candidates"],
            subject_confidence=kwargs["subject_confidence"],
            tile_candidate_limit=kwargs["tile_candidate_limit"],
            hand_candidate_limit=kwargs["hand_candidate_limit"],
            minimum_alignment_score=kwargs["minimum_alignment_score"],
            temporal_alignment=kwargs["temporal_alignment"],
        )

    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        return {
            13: ([tuple((TilePrediction(11, 0.1),) for _ in range(13))], [100.0])
        }

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition.recognize_hand_frames",
        fake_recognize_hand_frames,
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )
    recognize_shot_index(
        {
            "shots": [
                {
                    "shotId": "shot-limits",
                    "representative": {"image": "one.jpg"},
                }
            ]
        },
        root=tmp_path,
        classifier=_UnusedClassifier(),
        expected_tile_counts=(13,),
        tile_candidate_limit=7,
        hand_candidate_limit=96,
        minimum_alignment_score=0.82,
        temporal_alignment="row-ecc",
    )

    assert captured["tile_candidate_limit"] == 7
    assert captured["hand_candidate_limit"] == 96
    assert captured["minimum_alignment_score"] == 0.82
    assert captured["temporal_alignment"] == "row-ecc"


def test_shot_index_can_select_stratified_shot_ids(monkeypatch, tmp_path) -> None:
    def fake_extract(paths, *, counts, classifier, tile_candidate_limit, **kwargs):
        return {
            13: ([tuple((TilePrediction(11, 0.1),) for _ in range(13))], [100.0])
        }

    monkeypatch.setattr(
        "mleague_haihu_creator.hand_recognition._extract_predictions_by_count",
        fake_extract,
    )
    artifact, _ = recognize_shot_index(
        {
            "shots": [
                {"shotId": "first", "representative": {"image": "first.jpg"}},
                {"shotId": "second", "representative": {"image": "second.jpg"}},
            ]
        },
        root=tmp_path,
        classifier=_UnusedClassifier(),
        expected_tile_counts=(13,),
        shot_ids=("second",),
    )

    assert [value["observationRef"] for value in artifact["observations"]] == ["second"]
