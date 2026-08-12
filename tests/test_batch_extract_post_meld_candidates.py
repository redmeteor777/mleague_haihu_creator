from __future__ import annotations

import json
import sys
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from batch_extract_post_meld_candidates import VideoJob, run_batch  # noqa: E402


def test_batch_skips_readable_and_rebuilds_incomplete_output(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    raw_root = tmp_path / "raw"
    video_dir.mkdir()
    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")
    jobs = (
        VideoJob("a.mp4", "a", "a_"),
        VideoJob("b.mp4", "b", "b_"),
    )
    for job in jobs:
        (video_dir / job.filename).write_bytes(b"video")
    completed = raw_root / "a"
    completed.mkdir(parents=True)
    (completed / "predictions.json").write_text(
        json.dumps({"shotCount": 3}), encoding="utf-8"
    )
    incomplete = raw_root / "b"
    incomplete.mkdir(parents=True)
    stale = incomplete / "stale.txt"
    stale.write_text("stale", encoding="utf-8")
    calls: list[dict[str, object]] = []

    def fake_extractor(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        output = Path(kwargs["output_root"])
        assert not output.exists()
        output.mkdir(parents=True)
        (output / "predictions.json").write_text(
            json.dumps({"shotCount": 5}), encoding="utf-8"
        )
        return {"shotCount": 5}

    summary = run_batch(
        video_dir=video_dir,
        raw_root=raw_root,
        model_path=model,
        jobs=jobs,
        extractor=fake_extractor,
    )

    assert len(calls) == 1
    assert calls[0]["output_prefix"] == "b_"
    assert not stale.exists()
    assert summary["generatedCount"] == 1
    assert summary["skippedCount"] == 1


def test_unreadable_predictions_are_not_treated_as_complete(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    raw_root = tmp_path / "raw"
    video_dir.mkdir()
    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")
    job = VideoJob("a.mp4", "a", "a_")
    (video_dir / job.filename).write_bytes(b"video")
    output = raw_root / "a"
    output.mkdir(parents=True)
    (output / "predictions.json").write_text("{broken", encoding="utf-8")
    called = False

    def fake_extractor(**kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        target = Path(kwargs["output_root"])
        assert not target.exists()
        target.mkdir(parents=True)
        (target / "predictions.json").write_text("{}", encoding="utf-8")
        return {"shotCount": 0}

    run_batch(
        video_dir=video_dir,
        raw_root=raw_root,
        model_path=model,
        jobs=(job,),
        extractor=fake_extractor,
    )
    assert called
