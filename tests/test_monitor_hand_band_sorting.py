from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from tools.monitor_hand_band_sorting import (
    HashCache,
    PredictionCache,
    collect_snapshot,
    render_snapshot,
)


def _image(path: Path, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 10), color).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(
    run: Path,
    name: str,
    sha: str,
    group: str,
    band: str,
    *,
    present: bool,
) -> dict:
    output = run / group / band / name
    if present:
        _image(output, (100, 100, 100))
    return {
        "sourceSha256": sha,
        "destinationGroup": group,
        "destinationBand": band,
        "outputImage": output.resolve().as_posix(),
    }


def test_collect_snapshot_merges_runs_and_tracks_moved_accuracy(tmp_path: Path) -> None:
    training = tmp_path / "training"
    auto = tmp_path / "auto"
    sha_correct = _image(training / "count_13_14_a" / "correct.jpg", (1, 2, 3))
    sha_wrong = _image(training / "count_10_11_b" / "wrong.jpg", (4, 5, 6))
    sha_copy = _image(training / "exclude_a" / "copy.jpg", (7, 8, 9))
    sha_conflict = _image(training / "count_7_8_a" / "conflict.jpg", (10, 11, 12))
    (training / "exclude_b").mkdir(parents=True)
    (training / "exclude_b" / "conflict-copy.jpg").write_bytes(
        (training / "count_7_8_a" / "conflict.jpg").read_bytes()
    )
    sha_remaining = hashlib.sha256(b"remaining-source").hexdigest()
    sha_lost = hashlib.sha256(b"lost-source").hexdigest()

    run1 = auto / "20260101000000"
    run2 = auto / "20260102000000"
    records1 = [
        _record(run1, "correct.jpg", sha_correct, "high_confidence", "count_13_14", present=False),
        _record(run1, "wrong.jpg", sha_wrong, "high_confidence", "count_13_14", present=False),
        _record(run1, "copy.jpg", sha_copy, "needs_review", "exclude", present=True),
        _record(run1, "remaining.jpg", sha_remaining, "needs_review", "count_7_8", present=True),
        _record(run1, "lost.jpg", sha_lost, "needs_review", "count_4_5", present=False),
        _record(run1, "conflict.jpg", sha_conflict, "needs_review", "count_7_8", present=False),
    ]
    records2 = [
        _record(run2, "correct-again.jpg", sha_correct, "needs_review", "count_13_14", present=False)
    ]
    for run, records in ((run1, records1), (run2, records2)):
        run.mkdir(parents=True, exist_ok=True)
        (run / "predictions.json").write_text(
            json.dumps({"recordCount": len(records), "records": records}),
            encoding="utf-8",
        )
    (auto / "failed_run").mkdir(parents=True)

    snapshot = collect_snapshot(
        training_root=training,
        auto_sort_root=auto,
        repository_root=tmp_path,
        hash_cache=HashCache(),
    )

    assert snapshot["trainingTotal"] == 5
    assert snapshot["autoSortRemainingTotal"] == 2
    assert snapshot["predictionRunCount"] == 2
    assert snapshot["ignoredRunDirectoriesWithoutPredictions"] == ["failed_run"]
    assert snapshot["automaticOutputManuallyModified"] is False
    assert snapshot["groundTruthCreatedByHuman"] is True
    assert snapshot["sampleSelectionModifiedAfterReview"] is True
    assert snapshot["evaluationSamplesUsedForTraining"] is True
    assert snapshot["automaticEvaluationEligible"] is False
    total = snapshot["movementTotal"]
    assert total["predictionRecords"] == 7
    assert total["uniqueSourceCount"] == 6
    assert total["duplicatePredictionRecordCount"] == 1
    assert total["movedEvaluable"] == 3
    assert total["correct"] == 2
    assert total["incorrect"] == 1
    assert total["movedAccuracy"] == 0.666667
    assert total["trainingLabelConflict"] == 1
    assert total["removedButNotInTraining"] == 1
    assert total["copiedToTrainingButStillPresent"] == 1

    text = render_snapshot(snapshot)
    assert "66.67%" in text
    assert "failed_run" in text


def test_hash_cache_refreshes_after_file_change(tmp_path: Path) -> None:
    path = tmp_path / "image.jpg"
    first = _image(path, (1, 1, 1))
    cache = HashCache()
    assert cache.sha256(path) == first
    second = _image(path, (2, 2, 2))
    assert second != first
    assert cache.sha256(path) == second


def test_prediction_cache_refreshes_after_json_change(tmp_path: Path) -> None:
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps({"recordCount": 0, "records": []}), encoding="utf-8")
    cache = PredictionCache()
    assert cache.records(path, "run1") == []
    path.write_text(
        json.dumps(
            {
                "recordCount": 1,
                "records": [
                    {
                        "sourceSha256": "a",
                        "destinationGroup": "needs_review",
                        "destinationBand": "exclude",
                        "outputImage": "missing.jpg",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert cache.records(path, "run1")[0]["runId"] == "run1"
