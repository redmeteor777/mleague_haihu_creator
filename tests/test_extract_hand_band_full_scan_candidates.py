from __future__ import annotations

import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from extract_hand_band_full_scan_candidates import (  # noqa: E402
    PriorExtraction,
    find_prior_meld_extraction,
    load_run_state,
    merge_windows,
    run_batch,
    save_run_state,
    timestamp_in_windows,
)


def test_merge_windows_combines_overlapping_and_adjacent_ranges() -> None:
    merged = merge_windows([(10.0, 20.0), (15.0, 25.0), (30.0, 40.0), (5.0, 9.0)])
    assert merged == [(5.0, 9.0), (10.0, 25.0), (30.0, 40.0)]


def test_merge_windows_drops_empty_ranges() -> None:
    assert merge_windows([(10.0, 10.0), (5.0, 3.0), (1.0, 2.0)]) == [(1.0, 2.0)]


def test_timestamp_in_windows_is_half_open() -> None:
    windows = [(10.0, 20.0)]
    assert timestamp_in_windows(10.0, windows) is True
    assert timestamp_in_windows(19.999, windows) is True
    assert timestamp_in_windows(20.0, windows) is False
    assert timestamp_in_windows(9.999, windows) is False


def _write_prior_manifest(
    path: Path,
    *,
    source_video_path: str,
    windows: list[tuple[float, float]],
    output_images: list[Path],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sourceVideo": {"path": source_video_path},
        "meldWindows": [
            {"startSeconds": start, "endSeconds": end} for start, end in windows
        ],
        "records": [{"outputImage": str(image)} for image in output_images],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_find_prior_meld_extraction_matches_by_source_video_path(tmp_path: Path) -> None:
    video_path = tmp_path / "2026-07-20 10-46-21.mp4"
    video_path.write_bytes(b"not a real video")

    search_root = tmp_path / "post_meld_hand_candidates"
    output_image = tmp_path / "existing_output.jpg"
    output_image.write_bytes(b"fake jpeg bytes")

    _write_prior_manifest(
        search_root / "run1" / "_raw" / "2026-07-20_10-46-21" / "predictions.json",
        source_video_path=str(video_path),
        windows=[(100.0, 220.0), (200.0, 300.0)],
        output_images=[output_image],
    )
    # An unrelated video's manifest must not contribute windows or hashes.
    other_video = tmp_path / "2026-07-20 12-01-33.mp4"
    other_video.write_bytes(b"other video")
    _write_prior_manifest(
        search_root / "run1" / "_raw" / "2026-07-20_12-01-33" / "predictions.json",
        source_video_path=str(other_video),
        windows=[(0.0, 50.0)],
        output_images=[],
    )

    prior = find_prior_meld_extraction(video_path, search_root=search_root)

    assert len(prior.matched_manifest_paths) == 1
    assert prior.skip_windows == ((100.0, 300.0),)
    assert len(prior.existing_output_hashes) == 1


def test_find_prior_meld_extraction_returns_empty_for_unseen_video(tmp_path: Path) -> None:
    video_path = tmp_path / "2026-08-15 21-04-06.mp4"
    video_path.write_bytes(b"never scanned")
    search_root = tmp_path / "post_meld_hand_candidates"
    search_root.mkdir()

    prior = find_prior_meld_extraction(video_path, search_root=search_root)

    assert prior.matched_manifest_paths == ()
    assert prior.skip_windows == ()
    assert prior.existing_output_hashes == frozenset()


def test_find_prior_meld_extraction_ignores_its_own_prior_output(tmp_path: Path) -> None:
    video_path = tmp_path / "2026-08-16 10-00-00.mp4"
    video_path.write_bytes(b"video")
    search_root = tmp_path / "post_meld_hand_candidates"

    # Uses a path depth ("*/predictions.json") the glob does match, so this
    # test actually exercises the artifactType filter rather than merely
    # falling outside the search pattern.
    own_prior_manifest = search_root / "2026-08-16_10-00-00" / "predictions.json"
    own_prior_manifest.parent.mkdir(parents=True)
    own_prior_manifest.write_text(
        json.dumps(
            {
                "artifactType": "hand_band_full_scan_candidates",
                "sourceVideo": {"path": str(video_path)},
                "records": [{"outputImage": str(tmp_path / "unrelated.jpg")}],
            }
        ),
        encoding="utf-8",
    )

    prior = find_prior_meld_extraction(video_path, search_root=search_root)

    assert prior.matched_manifest_paths == ()
    assert prior.skip_windows == ()
    assert prior.existing_output_hashes == frozenset()


def test_find_prior_meld_extraction_merges_windows_from_multiple_runs(tmp_path: Path) -> None:
    video_path = tmp_path / "2026-08-11 12-40-19.mp4"
    video_path.write_bytes(b"video")
    search_root = tmp_path / "post_meld_hand_candidates"

    _write_prior_manifest(
        search_root / "run_a" / "_raw" / "2026-08-11_12-40-19" / "predictions.json",
        source_video_path=str(video_path),
        windows=[(0.0, 120.0)],
        output_images=[],
    )
    _write_prior_manifest(
        search_root / "run_b" / "_raw" / "2026-08-11_12-40-19" / "predictions.json",
        source_video_path=str(video_path),
        windows=[(500.0, 620.0)],
        output_images=[],
    )

    prior = find_prior_meld_extraction(video_path, search_root=search_root)

    assert len(prior.matched_manifest_paths) == 2
    assert prior.skip_windows == ((0.0, 120.0), (500.0, 620.0))


def test_run_state_round_trip(tmp_path: Path) -> None:
    run_state_path = tmp_path / "run_state.json"
    state = load_run_state(run_state_path)
    assert state["videos"] == {}

    state["videos"]["a.mp4"] = {"status": "completed"}
    save_run_state(run_state_path, state)

    reloaded = load_run_state(run_state_path)
    assert reloaded["videos"]["a.mp4"]["status"] == "completed"


def test_load_run_state_recovers_from_corrupt_file(tmp_path: Path) -> None:
    run_state_path = tmp_path / "run_state.json"
    run_state_path.write_text("{not valid json", encoding="utf-8")

    state = load_run_state(run_state_path)

    assert state["videos"] == {}


def test_run_batch_skips_already_completed_videos(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    (video_dir / "a.mp4").write_bytes(b"a")
    (video_dir / "b.mp4").write_bytes(b"b")

    run_state_path = tmp_path / "run_state.json"
    save_run_state(
        run_state_path,
        {
            "schemaVersion": 1,
            "artifactType": "hand_band_full_scan_run_state",
            "videos": {"a.mp4": {"status": "completed"}},
        },
    )

    calls: list[str] = []

    def fake_scanner(*, video_path: Path, output_root: Path, prior: PriorExtraction) -> dict[str, object]:
        calls.append(video_path.name)
        output_root.mkdir(parents=True)
        return {"shotCount": 0, "shotsSkippedAsDuplicate": 0, "framesScanned": 1}

    summary = run_batch(
        video_dir=video_dir,
        output_root=tmp_path / "out",
        run_state_path=run_state_path,
        scanner=fake_scanner,
        prior_finder=lambda video_path, *, search_root: PriorExtraction((), (), frozenset()),
    )

    assert calls == ["b.mp4"]
    assert summary["totalVideosFound"] == 2
    assert summary["pendingAtStart"] == 1
    state = load_run_state(run_state_path)
    assert state["videos"]["b.mp4"]["status"] == "completed"
    assert state["videos"]["a.mp4"]["status"] == "completed"


def test_run_batch_continues_after_a_failure(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    (video_dir / "bad.mp4").write_bytes(b"bad")
    (video_dir / "good.mp4").write_bytes(b"good")

    run_state_path = tmp_path / "run_state.json"

    def flaky_scanner(*, video_path: Path, output_root: Path, prior: PriorExtraction) -> dict[str, object]:
        if video_path.name == "bad.mp4":
            raise RuntimeError("ffmpeg exploded")
        output_root.mkdir(parents=True)
        return {"shotCount": 1, "shotsSkippedAsDuplicate": 0, "framesScanned": 1}

    summary = run_batch(
        video_dir=video_dir,
        output_root=tmp_path / "out",
        run_state_path=run_state_path,
        scanner=flaky_scanner,
        prior_finder=lambda video_path, *, search_root: PriorExtraction((), (), frozenset()),
    )

    assert summary["processedThisRun"] == 2
    state = load_run_state(run_state_path)
    assert state["videos"]["bad.mp4"]["status"] == "failed"
    assert "ffmpeg exploded" in state["videos"]["bad.mp4"]["error"]
    assert state["videos"]["good.mp4"]["status"] == "completed"


def test_run_batch_respects_limit(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (video_dir / name).write_bytes(name.encode())

    run_state_path = tmp_path / "run_state.json"

    def scanner(*, video_path: Path, output_root: Path, prior: PriorExtraction) -> dict[str, object]:
        output_root.mkdir(parents=True)
        return {"shotCount": 0, "shotsSkippedAsDuplicate": 0, "framesScanned": 0}

    summary = run_batch(
        video_dir=video_dir,
        output_root=tmp_path / "out",
        run_state_path=run_state_path,
        limit=2,
        scanner=scanner,
        prior_finder=lambda video_path, *, search_root: PriorExtraction((), (), frozenset()),
    )

    assert summary["processedThisRun"] == 2
