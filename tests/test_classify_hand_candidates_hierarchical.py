from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
from PIL import Image


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import classify_hand_candidates_hierarchical as classifier  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from mleague_haihu_creator.hand_angle_router import (  # noqa: E402
    EMPTY_NAMEPLATE_EVIDENCE,
    NameplateAngleResult,
)


def test_confidence_groups_use_half_open_two_percent_bins() -> None:
    assert classifier._confidence_group(0.0, bin_width_percent=2) == "confidence_00_02"
    assert (
        classifier._confidence_group(0.019999, bin_width_percent=2)
        == "confidence_00_02"
    )
    assert classifier._confidence_group(0.02, bin_width_percent=2) == "confidence_02_04"
    assert classifier._confidence_group(0.98, bin_width_percent=2) == "confidence_98_100"
    assert classifier._confidence_group(1.0, bin_width_percent=2) == "confidence_98_100"
    assert (
        classifier._confidence_group(None, bin_width_percent=2)
        == "confidence_unavailable"
    )


def test_classifier_can_materialize_two_percent_confidence_bins(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    source = input_dir / "sample.jpg"
    Image.fromarray(np.full((90, 160, 3), 180, dtype=np.uint8)).save(source)
    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")

    monkeypatch.setattr(classifier, "_load_artifact", lambda _: {})
    monkeypatch.setattr(
        classifier,
        "route_physical_nameplate_angle",
        lambda *_args, **_kwargs: NameplateAngleResult(
            angle_class="angle_a",
            confidence=0.5,
            evidence=EMPTY_NAMEPLATE_EVIDENCE,
            profile_version="test",
            reason_code=None,
        ),
    )
    monkeypatch.setattr(
        classifier,
        "build_hand_band_model_input_for_angle",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        classifier,
        "predict_hierarchy",
        lambda *_args, **_kwargs: {
            "status": "predicted",
            "predictedBand": "count_10_11",
            "pathConfidence": 0.959,
            "selectedStageProbabilities": [0.959],
            "stages": {},
            "reason": None,
        },
    )

    output = tmp_path / "output"
    result = classifier.classify_candidates(
        input_dir=input_dir,
        output_root=output,
        model_path=model,
        confidence_bin_width_percent=2,
    )

    expected = output / "confidence_94_96" / "count_10_11_a" / source.name
    assert expected.is_file()
    assert result["confidenceBinWidthPercent"] == 2
    assert result["records"][0]["destinationGroup"] == "confidence_94_96"


def test_classifier_copies_source_and_adds_angle_suffix(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    source = input_dir / "sample.jpg"
    Image.fromarray(np.full((90, 160, 3), 180, dtype=np.uint8)).save(source)
    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")

    monkeypatch.setattr(classifier, "_load_artifact", lambda _: {})
    monkeypatch.setattr(
        classifier,
        "route_physical_nameplate_angle",
        lambda *_args, **_kwargs: NameplateAngleResult(
            angle_class="angle_b",
            confidence=0.5,
            evidence=EMPTY_NAMEPLATE_EVIDENCE,
            profile_version="test",
            reason_code=None,
        ),
    )
    monkeypatch.setattr(
        classifier,
        "build_hand_band_model_input_for_angle",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        classifier,
        "predict_hierarchy",
        lambda *_args, **_kwargs: {
            "status": "predicted",
            "predictedBand": "count_7_8",
            "pathConfidence": 0.97,
            "selectedStageProbabilities": [0.99, 0.98, 0.97],
            "stages": {},
            "reason": None,
        },
    )

    output = tmp_path / "output"
    result = classifier.classify_candidates(
        input_dir=input_dir, output_root=output, model_path=model
    )

    assert source.is_file()
    copied = output / "high_confidence" / "count_7_8_b" / source.name
    assert copied.is_file()
    assert result["sourceRemainingCount"] == 1
    assert result["records"][0]["angleClass"] == "angle_b"
    assert result["records"][0]["destinationBand"] == "count_7_8_b"


def test_unresolved_angle_is_copied_to_review_not_a_hand(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    source = input_dir / "sample.jpg"
    Image.fromarray(np.full((90, 160, 3), 180, dtype=np.uint8)).save(source)
    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")

    monkeypatch.setattr(classifier, "_load_artifact", lambda _: {})
    monkeypatch.setattr(
        classifier,
        "route_physical_nameplate_angle",
        lambda *_args, **_kwargs: NameplateAngleResult(
            angle_class="not_a_hand",
            confidence=0.0,
            evidence=EMPTY_NAMEPLATE_EVIDENCE,
            profile_version="test",
            reason_code="nameplate_not_detected",
        ),
    )

    output = tmp_path / "output"
    result = classifier.classify_candidates(
        input_dir=input_dir, output_root=output, model_path=model
    )

    assert source.is_file()
    assert (output / "needs_review" / "not_a_hand" / source.name).is_file()
    assert result["records"][0]["reason"] == "camera_angle_not_resolved"


def test_roi_cascade_skips_b_after_high_confidence_normal_a(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "sample.jpg"
    Image.fromarray(np.full((90, 160, 3), 180, dtype=np.uint8)).save(source)
    calls: list[str] = []

    def fake_input(_rgb, *, angle_class):
        calls.append(angle_class)
        return angle_class

    monkeypatch.setattr(classifier, "build_hand_band_model_input_for_angle", fake_input)
    monkeypatch.setattr(
        classifier,
        "predict_hierarchy",
        lambda _artifact, model_input: {
            "status": "predicted",
            "predictedBand": "count_13_14",
            "pathConfidence": 0.99,
            "selectedStageProbabilities": [0.99],
            "stages": {},
            "reason": None,
        },
    )

    record = classifier._predict_candidate(
        source,
        artifact={},
        angle_profile=object(),
        output_root=tmp_path / "output",
        angle_aware=True,
        angle_strategy="roi_cascade",
        destination_bands=classifier.ANGLE_DESTINATION_BANDS,
    )

    assert calls == ["angle_a"]
    assert record["destinationBand"] == "count_13_14_a"
    assert record["angleBEvaluated"] is False


def test_roi_cascade_tries_b_after_a_is_not_a_hand(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "sample.jpg"
    Image.fromarray(np.full((90, 160, 3), 180, dtype=np.uint8)).save(source)
    calls: list[str] = []

    def fake_input(_rgb, *, angle_class):
        calls.append(angle_class)
        return angle_class

    def fake_predict(_artifact, model_input):
        if model_input == "angle_a":
            band, confidence = "not_a_hand", 0.99
        else:
            band, confidence = "count_10_11", 0.98
        return {
            "status": "predicted",
            "predictedBand": band,
            "pathConfidence": confidence,
            "selectedStageProbabilities": [confidence],
            "stages": {},
            "reason": None,
        }

    monkeypatch.setattr(classifier, "build_hand_band_model_input_for_angle", fake_input)
    monkeypatch.setattr(classifier, "predict_hierarchy", fake_predict)

    record = classifier._predict_candidate(
        source,
        artifact={},
        angle_profile=object(),
        output_root=tmp_path / "output",
        angle_aware=True,
        angle_strategy="roi_cascade",
        destination_bands=classifier.ANGLE_DESTINATION_BANDS,
    )

    assert calls == ["angle_a", "angle_b"]
    assert record["destinationBand"] == "count_10_11_b"
    assert record["angleBEvaluated"] is True


def test_roi_cascade_tries_b_below_early_accept_threshold(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "sample.jpg"
    Image.fromarray(np.full((90, 160, 3), 180, dtype=np.uint8)).save(source)
    calls: list[str] = []

    def fake_input(_rgb, *, angle_class):
        calls.append(angle_class)
        return angle_class

    def fake_predict(_artifact, model_input):
        confidence = 0.49 if model_input == "angle_a" else 0.80
        return {
            "status": "predicted",
            "predictedBand": "count_10_11",
            "pathConfidence": confidence,
            "selectedStageProbabilities": [confidence],
            "stages": {},
            "reason": None,
        }

    monkeypatch.setattr(classifier, "build_hand_band_model_input_for_angle", fake_input)
    monkeypatch.setattr(classifier, "predict_hierarchy", fake_predict)

    record = classifier._predict_candidate(
        source,
        artifact={},
        angle_profile=object(),
        output_root=tmp_path / "output",
        angle_aware=True,
        angle_strategy="roi_cascade",
        destination_bands=classifier.ANGLE_DESTINATION_BANDS,
    )

    assert calls == ["angle_a", "angle_b"]
    assert record["destinationBand"] == "count_10_11_b"


def test_participant_gate_fixes_a_when_left_hander_is_absent(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "meld20260720_1046_w001_hand-shot-0001.jpg"
    Image.fromarray(np.full((90, 160, 3), 180, dtype=np.uint8)).save(source)
    calls: list[str] = []

    def fake_input(_rgb, *, angle_class):
        calls.append(angle_class)
        return angle_class

    monkeypatch.setattr(classifier, "build_hand_band_model_input_for_angle", fake_input)
    monkeypatch.setattr(
        classifier,
        "predict_hierarchy",
        lambda *_args: {
            "status": "predicted",
            "predictedBand": "exclude",
            "pathConfidence": 0.90,
            "selectedStageProbabilities": [0.90],
            "stages": {},
            "reason": None,
        },
    )
    record = classifier._predict_candidate(
        source,
        artifact={},
        angle_profile=object(),
        output_root=tmp_path / "output",
        angle_aware=True,
        angle_strategy="participant_roi_cascade",
        destination_bands=classifier.ANGLE_DESTINATION_BANDS,
        participant_catalog={
            "20260720_1046": (
                "2026-07-20 10-46-21.mp4",
                ("萩原聖人", "瑞原明奈", "東城りお", "醍醐大"),
            )
        },
        confirmed_left_handed_players=frozenset({"鈴木大介"}),
    )
    assert calls == ["angle_a"]
    assert record["destinationBand"] == "exclude_a"
    assert record["angleBEvaluated"] is False
    assert record["participantGate"]["angleBPossible"] is False


def test_participant_nameplate_uses_nameplate_when_left_hander_is_present(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "meld20260720_1201_w001_hand-shot-0001.jpg"
    Image.fromarray(np.full((90, 160, 3), 180, dtype=np.uint8)).save(source)
    expected = NameplateAngleResult(
        angle_class="angle_b",
        confidence=0.91,
        evidence=EMPTY_NAMEPLATE_EVIDENCE,
        profile_version="test",
        reason_code=None,
    )
    monkeypatch.setattr(
        classifier,
        "route_participant_nameplate_angle",
        lambda *_args, **_kwargs: type(
            "Result",
            (),
            {
                "angle_class": "angle_b",
                "confidence": 0.91,
                "reason_code": "physical_nameplate_angle_b",
                "participant_gate": type(
                    "Gate",
                    (),
                    {
                        "status": "resolved",
                        "source_video": "2026-07-20 12-01-33.mp4",
                        "players": ("鈴木大介", "本田朋広", "小林剛", "浅井堂岐"),
                        "left_handed_players": ("鈴木大介",),
                        "angle_b_possible": True,
                        "reason": "confirmed_left_handed_player_present",
                    },
                )(),
                "nameplate_result": expected,
            },
        )(),
    )
    monkeypatch.setattr(
        classifier,
        "build_hand_band_model_input_for_angle",
        lambda _rgb, *, angle_class: angle_class,
    )
    monkeypatch.setattr(
        classifier,
        "predict_hierarchy",
        lambda _artifact, model_input: {
            "status": "predicted",
            "predictedBand": "count_10_11",
            "pathConfidence": 0.97,
            "selectedStageProbabilities": [0.97],
            "stages": {},
            "reason": None,
        },
    )
    record = classifier._predict_candidate(
        source,
        artifact={},
        angle_profile=object(),
        output_root=tmp_path / "output",
        angle_aware=True,
        angle_strategy="participant_nameplate",
        destination_bands=classifier.ANGLE_DESTINATION_BANDS,
        participant_catalog={},
        confirmed_left_handed_players=frozenset({"鈴木大介"}),
    )
    assert record["destinationBand"] == "count_10_11_b"
    assert record["angleReasonCode"] == "physical_nameplate_angle_b"


def test_classifier_checkpoints_completed_batches_and_resumes_after_failure(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    sources = []
    for index in range(5):
        source = input_dir / f"sample-{index:02d}.jpg"
        Image.fromarray(np.full((24, 32, 3), 100 + index, dtype=np.uint8)).save(
            source
        )
        sources.append(source)
    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")
    output = tmp_path / "output"

    monkeypatch.setattr(classifier, "_load_artifact", lambda _: {})
    first_run_calls: list[str] = []

    def interrupted_prediction(path: Path, *, output_root: Path, **_kwargs):
        first_run_calls.append(path.name)
        if path.name == "sample-02.jpg":
            raise RuntimeError("synthetic interruption")
        destination = output_root / "high_confidence" / "count_13_14_a" / path.name
        return {
            "sourceImage": path.resolve().as_posix(),
            "sourceSha256": classifier._sha256(path),
            "status": "predicted",
            "predictedBand": "count_13_14",
            "pathConfidence": 0.99,
            "destinationBand": "count_13_14_a",
            "destinationGroup": "high_confidence",
            "outputImage": destination.resolve().as_posix(),
        }

    monkeypatch.setattr(classifier, "_predict_candidate", interrupted_prediction)
    with np.testing.assert_raises_regex(RuntimeError, "synthetic interruption"):
        classifier.classify_candidates(
            input_dir=input_dir,
            output_root=output,
            model_path=model,
            workers=1,
            checkpoint_interval=2,
        )

    checkpoint_path = output / classifier.CHECKPOINT_FILENAME
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert checkpoint["completedCount"] == 2
    assert len(checkpoint["records"]) == 2
    assert (output / "high_confidence" / "count_13_14_a" / sources[0].name).is_file()
    assert (output / "high_confidence" / "count_13_14_a" / sources[1].name).is_file()

    resumed_calls: list[str] = []

    def successful_prediction(path: Path, *, output_root: Path, **_kwargs):
        resumed_calls.append(path.name)
        destination = output_root / "high_confidence" / "count_13_14_a" / path.name
        return {
            "sourceImage": path.resolve().as_posix(),
            "sourceSha256": classifier._sha256(path),
            "status": "predicted",
            "predictedBand": "count_13_14",
            "pathConfidence": 0.99,
            "destinationBand": "count_13_14_a",
            "destinationGroup": "high_confidence",
            "outputImage": destination.resolve().as_posix(),
        }

    monkeypatch.setattr(classifier, "_predict_candidate", successful_prediction)
    result = classifier.classify_candidates(
        input_dir=input_dir,
        output_root=output,
        model_path=model,
        workers=1,
        checkpoint_interval=2,
    )

    assert resumed_calls == [source.name for source in sources[2:]]
    assert result["resumedFromCount"] == 2
    assert result["outputCount"] == 5
    assert not checkpoint_path.exists()
    assert (output / classifier.FINAL_FILENAME).is_file()
    assert all(
        (output / "high_confidence" / "count_13_14_a" / source.name).is_file()
        for source in sources
    )


def test_classifier_rejects_resume_when_input_inventory_changes(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    for index in range(3):
        Image.fromarray(np.full((24, 32, 3), 120, dtype=np.uint8)).save(
            input_dir / f"sample-{index:02d}.jpg"
        )
    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")
    output = tmp_path / "output"
    monkeypatch.setattr(classifier, "_load_artifact", lambda _: {})

    def fail_after_first_batch(path: Path, *, output_root: Path, **_kwargs):
        if path.name == "sample-02.jpg":
            raise RuntimeError("stop")
        destination = output_root / "high_confidence" / "count_13_14_a" / path.name
        return {
            "sourceImage": path.resolve().as_posix(),
            "sourceSha256": classifier._sha256(path),
            "destinationBand": "count_13_14_a",
            "destinationGroup": "high_confidence",
            "outputImage": destination.resolve().as_posix(),
        }

    monkeypatch.setattr(classifier, "_predict_candidate", fail_after_first_batch)
    with np.testing.assert_raises(RuntimeError):
        classifier.classify_candidates(
            input_dir=input_dir,
            output_root=output,
            model_path=model,
            workers=1,
            checkpoint_interval=2,
        )
    Image.fromarray(np.full((24, 32, 3), 130, dtype=np.uint8)).save(
        input_dir / "sample-03.jpg"
    )
    with np.testing.assert_raises_regex(ValueError, "inputPaths"):
        classifier.classify_candidates(
            input_dir=input_dir,
            output_root=output,
            model_path=model,
            workers=1,
            checkpoint_interval=2,
        )


def test_default_checkpoint_interval_is_five_hundred() -> None:
    assert classifier.DEFAULT_CHECKPOINT_INTERVAL == 500
