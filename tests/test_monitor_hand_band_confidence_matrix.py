from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from tools.monitor_hand_band_confidence_matrix import (
    collect_confidence_matrix,
    find_latest_run,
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
        "status": "predicted",
        "predictedBand": band.removesuffix("_a").removesuffix("_b"),
        "destinationGroup": group,
        "destinationBand": band,
        "outputImage": output.resolve().as_posix(),
    }


def test_matrix_combines_angles_and_tracks_moved_results(tmp_path: Path) -> None:
    training = tmp_path / "training"
    run = tmp_path / "auto" / "20260102030405"
    correct_sha = _image(training / "count_10_11_b" / "correct.jpg", (1, 2, 3))
    wrong_sha = _image(training / "count_7_8_a" / "wrong.jpg", (4, 5, 6))
    remaining_sha = hashlib.sha256(b"remaining").hexdigest()
    lost_sha = hashlib.sha256(b"lost").hexdigest()
    records = [
        _record(run, "remaining.jpg", remaining_sha, "confidence_96_98", "count_10_11_a", present=True),
        _record(run, "correct.jpg", correct_sha, "confidence_96_98", "count_10_11_b", present=False),
        _record(run, "wrong.jpg", wrong_sha, "confidence_96_98", "count_10_11_a", present=False),
        _record(run, "lost.jpg", lost_sha, "confidence_20_22", "exclude_a", present=False),
    ]
    run.mkdir(parents=True, exist_ok=True)
    (run / "hierarchical_predictions.json").write_text(
        json.dumps({"outputCount": len(records), "records": records}),
        encoding="utf-8",
    )

    snapshot = collect_confidence_matrix(
        run_root=run,
        training_root=training,
        repository_root=tmp_path,
    )

    cell = snapshot["cells"]["confidence_96_98"]["count_10_11"]
    assert cell["predictionRecords"] == 3
    assert cell["remaining"] == 1
    assert cell["movedEvaluable"] == 2
    assert cell["correct"] == 1
    assert cell["incorrect"] == 1
    assert cell["diagnosticAgreement"] == 0.5
    assert snapshot["cells"]["confidence_20_22"]["exclude"]["removedButNotInTraining"] == 1
    assert snapshot["totals"]["predictionRecords"] == 4
    assert snapshot["automaticEvaluationEligible"] is False

    text = render_snapshot(snapshot)
    assert "1|50.0" in text
    assert "A/B are combined" in text
    assert "not-hand" in text
    assert text.count("[Confidence (rows) x predicted class (columns)]") == 1


def test_find_latest_run_ignores_directories_without_hierarchical_predictions(
    tmp_path: Path,
) -> None:
    old = tmp_path / "20260101000000"
    latest = tmp_path / "20260103000000"
    ignored = tmp_path / "20260104000000"
    for path in (old, latest, ignored):
        path.mkdir()
    for path in (old, latest):
        (path / "hierarchical_predictions.json").write_text(
            json.dumps({"outputCount": 0, "records": []}), encoding="utf-8"
        )
    assert find_latest_run(tmp_path) == latest


def test_matrix_includes_empty_confidence_directories(tmp_path: Path) -> None:
    training = tmp_path / "training"
    run = tmp_path / "auto" / "20260102030405"
    (run / "confidence_00_02").mkdir(parents=True)
    (run / "hierarchical_predictions.json").write_text(
        json.dumps({"outputCount": 0, "records": []}), encoding="utf-8"
    )
    snapshot = collect_confidence_matrix(run_root=run, training_root=training)
    assert snapshot["confidenceGroups"] == ["confidence_00_02"]
    assert snapshot["cells"]["confidence_00_02"]["count_13_14"]["remaining"] == 0
    assert "00-02%" not in render_snapshot(snapshot)
