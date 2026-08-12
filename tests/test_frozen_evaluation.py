from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import joblib
import numpy as np

from mleague_haihu_creator.frozen_evaluation import (
    append_video_use,
    assert_video_stable,
    assert_video_unused,
    assert_expected_video_identity,
    build_training_snapshot,
    estimate_diagnostic_bytes,
    find_video_references,
    freeze_artifact_tree,
    migrate_hog_colour_model_provenance,
    run_foreground_stage,
    sha256_file,
    verify_training_snapshot,
    verify_frozen_artifact_tree,
    write_run_manifest,
)
from mleague_haihu_creator.learned_tile_classifier import (
    HOG_COLOUR_FEATURE_ID,
    HOG_COLOUR_MODEL_CONFIG,
    TILE_FOLDER_CODES,
    TileHogColourSvmClassifier,
    _new_model,
    train_hog_colour_svm,
    validate_hog_colour_model_payload,
)
from PIL import Image


def test_video_stability_uses_configured_number_of_checks(
    tmp_path: Path,
) -> None:
    video = tmp_path / "dummy.mp4"
    video.write_bytes(b"not a real video")
    sleeps: list[float] = []
    result = assert_video_stable(
        video, checks=3, interval_seconds=0.25, sleeper=sleeps.append
    )
    assert result.size == len(b"not a real video")
    assert sleeps == [0.25, 0.25]
    expected_mtime = datetime.fromtimestamp(
        result.mtime_ns / 1_000_000_000, tz=timezone.utc
    ).replace(microsecond=0)
    assert_expected_video_identity(
        video,
        result,
        expected_path=video,
        expected_size=len(b"not a real video"),
        expected_mtime=expected_mtime.isoformat(),
    )


def test_video_registry_is_append_only_and_blocks_reuse(
    tmp_path: Path,
) -> None:
    video = tmp_path / "dummy.mp4"
    video.write_bytes(b"x")
    registry = tmp_path / "usage.jsonl"
    append_video_use(
        registry, video, usage="automatic_scan", run_id="first-run"
    )
    with pytest.raises(RuntimeError, match="video is not unused"):
        assert_video_unused(video, registry)
    rows = [
        json.loads(line)
        for line in registry.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["runId"] == "first-run"
    with pytest.raises(RuntimeError, match="already has"):
        append_video_use(
            registry, video, usage="evaluation", run_id="second-run"
        )


def test_artifact_reference_blocks_video_even_without_registry(
    tmp_path: Path,
) -> None:
    video = tmp_path / "dummy.mp4"
    video.write_bytes(b"x")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    report = artifacts / "run.json"
    report.write_text(
        json.dumps({"sourceVideo": str(video.resolve())}),
        encoding="utf-8",
    )
    assert find_video_references(video, [artifacts]) == [
        str(report.resolve())
    ]
    with pytest.raises(RuntimeError, match="artifactReferences"):
        assert_video_unused(
            video, tmp_path / "missing_registry.jsonl",
            artifact_roots=[artifacts],
        )


def test_metadata_only_preflight_report_does_not_mark_video_used(
    tmp_path: Path,
) -> None:
    video = tmp_path / "dummy.mp4"
    video.write_bytes(b"x")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "video_preflight.json").write_text(
        json.dumps(
            {"video": str(video.resolve()), "videoContentRead": False}
        ),
        encoding="utf-8",
    )
    assert find_video_references(video, [artifacts]) == []


def test_metadata_only_preflight_audit_does_not_self_invalidate(
    tmp_path: Path,
) -> None:
    video = tmp_path / "dummy.mp4"
    video.write_bytes(b"x")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    audit = artifacts / "process_audit.jsonl"
    audit.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "started",
                        "stage": "video_preflight",
                        "command": ["video-preflight", "--video", str(video)],
                    }
                ),
                json.dumps(
                    {
                        "event": "finished",
                        "stage": "video_preflight",
                        "videoContentRead": False,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert find_video_references(video, [artifacts]) == []


def test_training_snapshot_contains_all_classes_and_sources(
    tmp_path: Path,
) -> None:
    training = tmp_path / "train"
    manifest = training / "manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest_rows = []
    for index, label in enumerate(TILE_FOLDER_CODES):
        filename = f"sample_{index:02d}.png"
        directory = training / "classified" / "full" / label
        directory.mkdir(parents=True)
        Image.new("RGB", (4, 4), (index, index, index)).save(
            directory / filename
        )
        manifest_rows.append(
            {
                "path": f"unclassified/{filename}",
                "sourceVideo": f"C:/known/video_{index:02d}.mp4",
            }
        )
    manifest.write_text(
        "".join(json.dumps(row) + "\n" for row in manifest_rows),
        encoding="utf-8",
    )
    output = tmp_path / "snapshot.jsonl"
    result = build_training_snapshot(training, manifest, output)
    assert result["sampleCount"] == len(TILE_FOLDER_CODES)
    assert result["classCount"] == len(TILE_FOLDER_CODES)
    assert len(output.read_text(encoding="utf-8").splitlines()) == len(
        TILE_FOLDER_CODES
    )


def test_diagnostic_estimate_includes_fixed_overhead() -> None:
    result = estimate_diagnostic_bytes(
        100, max_width=48, max_height=80, safety_factor=1.5
    )
    assert result > 100 * 48 * 80 * 3


def test_foreground_stage_records_start_and_finish(
    tmp_path: Path,
) -> None:
    result = run_foreground_stage(
        [sys.executable, "-c", "print('ok')"],
        tmp_path,
        stage="unit",
        timeout_seconds=10,
    )
    assert result["returnCode"] == 0
    assert result["timedOut"] is False
    rows = [
        json.loads(line)
        for line in (tmp_path / "process_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["event"] for row in rows] == ["started", "finished"]
    assert rows[0]["pid"] == rows[1]["pid"]


def _fitted_production_payload(*, provenance: bool) -> dict[str, object]:
    model = _new_model()
    features = np.asarray(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [1.0, 1.0],
            [1.1, 1.2],
        ]
    )
    labels = np.asarray(["1m", "1m", "2m", "2m"])
    model.fit(features, labels)
    payload: dict[str, object] = {
        "artifactType": "hog_colour_tile_classifier",
        "sampleCount": 1,
        "classCount": 1,
        "labelToCode": TILE_FOLDER_CODES,
        "featureId": HOG_COLOUR_FEATURE_ID,
        "modelConfig": HOG_COLOUR_MODEL_CONFIG,
        "model": model,
    }
    if provenance:
        payload["provenance"] = {
            "trainingFingerprint": "A",
            "snapshotSha256": "B",
            "sourceManifestSha256": "C",
            "trainingSamples": [
                {
                    "relativePath": "classified/full/1m/sample.png",
                    "label": "1m",
                    "sha256": "D",
                    "sourceVideo": "C:/known/video.mp4",
                }
            ],
            "featureId": HOG_COLOUR_FEATURE_ID,
            "modelConfig": HOG_COLOUR_MODEL_CONFIG,
        }
    return payload


def test_frozen_model_requires_production_configuration_and_provenance() -> None:
    payload = _fitted_production_payload(provenance=True)
    result = validate_hog_colour_model_payload(
        payload,
        require_provenance=True,
    )
    assert result["featureId"] == HOG_COLOUR_FEATURE_ID

    wrong = dict(payload)
    wrong["model"] = _new_model()
    wrong["model"].set_params(svc__C=10.0)
    with pytest.raises(ValueError, match="parameters differ"):
        validate_hog_colour_model_payload(wrong, require_provenance=True)

    without_provenance = _fitted_production_payload(provenance=False)
    with pytest.raises(ValueError, match="provenance is required"):
        validate_hog_colour_model_payload(without_provenance)


def test_inference_classifier_rejects_missing_provenance_by_default(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "model.joblib"
    joblib.dump(_fitted_production_payload(provenance=False), artifact)
    with pytest.raises(ValueError, match="provenance is required"):
        TileHogColourSvmClassifier(artifact)


def test_production_training_delegates_to_snapshot_provenance_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    training = tmp_path / "train"
    training.mkdir()
    manifest = training / "manifest.jsonl"
    manifest.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "model.joblib"
    calls: list[tuple[str, tuple[object, ...]]] = []

    def fake_snapshot(*args: object) -> dict[str, int]:
        calls.append(("snapshot", args))
        Path(args[2]).write_text("{}\n", encoding="utf-8")
        return {"sampleCount": 1}

    def fake_train(*args: object) -> dict[str, int]:
        calls.append(("train_provenance", args))
        return {"sampleCount": 1, "classCount": 1}

    monkeypatch.setattr(
        "mleague_haihu_creator.frozen_evaluation.build_training_snapshot",
        fake_snapshot,
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.frozen_evaluation.train_provenance_model",
        fake_train,
    )

    result = train_hog_colour_svm(training, output)

    assert result == {"sampleCount": 1, "classCount": 1}
    assert [name for name, _ in calls] == ["snapshot", "train_provenance"]
    assert calls[0][1][1] == manifest
    assert calls[1][1][3] == output


def test_migrate_model_provenance_preserves_pipeline_and_embeds_rows(
    tmp_path: Path,
) -> None:
    training = tmp_path / "train"
    image_path = training / "classified" / "full" / "1m" / "sample.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4), (20, 30, 40)).save(image_path)
    row = {
        "relativePath": image_path.relative_to(training).as_posix(),
        "label": "1m",
        "sha256": sha256_file(image_path),
        "sourceVideo": "C:/known/video.mp4",
    }
    snapshot = tmp_path / "snapshot.jsonl"
    snapshot.write_text(json.dumps(row, sort_keys=True) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"path": image_path.name, "sourceVideo": row["sourceVideo"]})
        + "\n",
        encoding="utf-8",
    )
    base = tmp_path / "base.joblib"
    base_payload = _fitted_production_payload(provenance=True)
    del base_payload["provenance"]["trainingSamples"]
    base_payload["provenance"]["trainingFingerprint"] = (
        verify_training_snapshot(training, snapshot)
    )
    base_payload["provenance"]["snapshotSha256"] = sha256_file(snapshot)
    base_payload["provenance"]["sourceManifestSha256"] = sha256_file(manifest)
    base_model_hash = joblib.hash(base_payload["model"])
    joblib.dump(base_payload, base)
    output = tmp_path / "migrated.joblib"

    migrate_hog_colour_model_provenance(
        base, training, snapshot, manifest, output
    )

    migrated = joblib.load(output)
    validate_hog_colour_model_payload(migrated)
    assert joblib.hash(migrated["model"]) == base_model_hash
    assert migrated["provenance"]["trainingSamples"] == [row]


def test_inference_classifier_has_no_fit_entrypoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _fitted_production_payload(provenance=True)
    artifact = tmp_path / "model.joblib"
    joblib.dump(payload, artifact)
    classifier = TileHogColourSvmClassifier(
        artifact,
        require_provenance=True,
    )
    assert not hasattr(classifier, "fit")

    def forbidden_fit(*args: object, **kwargs: object) -> None:
        raise AssertionError("fit must not be called during inference")

    monkeypatch.setattr(classifier._model, "fit", forbidden_fit)
    monkeypatch.setattr(
        "mleague_haihu_creator.learned_tile_classifier.hog_colour_feature",
        lambda rgb: np.asarray([0.05, 0.1]),
    )
    predictions = classifier.predict(np.zeros((4, 4, 3), dtype=np.uint8))
    assert predictions


def test_run_manifest_requires_inputs_inside_run_root(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    inputs = run_root / "input_snapshot"
    inputs.mkdir(parents=True)
    preflight = inputs / "video_preflight.json"
    preflight.write_text(
        json.dumps(
            {
                "video": "D:/video.mp4",
                "size": 123,
                "mtimeNs": 456,
            }
        ),
        encoding="utf-8",
    )
    snapshot = inputs / "training_snapshot.jsonl"
    snapshot.write_text("{}\n", encoding="utf-8")
    model = inputs / "model.joblib"
    model.write_bytes(b"model")
    result = write_run_manifest(
        run_root / "run_manifest.json",
        run_id="run-1",
        video_preflight_path=preflight,
        training_snapshot_path=snapshot,
        model_path=model,
    )
    assert result["videoContentReadAtCreation"] is False
    outside = tmp_path / "outside.joblib"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError, match="escapes run root"):
        write_run_manifest(
            run_root / "other.json",
            run_id="run-2",
            video_preflight_path=preflight,
            training_snapshot_path=snapshot,
            model_path=outside,
        )


def test_freeze_manifest_detects_changed_automatic_output(
    tmp_path: Path,
) -> None:
    automatic = tmp_path / "run" / "automatic"
    automatic.mkdir(parents=True)
    artifact = automatic / "recognition.json"
    artifact.write_text('{"value":1}\n', encoding="utf-8")
    manifest = tmp_path / "run" / "freeze_manifest.json"
    result = freeze_artifact_tree(automatic, manifest)
    assert len(result["files"]) == 1
    assert verify_frozen_artifact_tree(manifest)["passed"] is True
    artifact.write_text('{"value":2}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed"):
        verify_frozen_artifact_tree(manifest)
