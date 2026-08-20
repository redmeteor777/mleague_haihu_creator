from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .video import probe_video


@dataclass(frozen=True)
class SnapshotRun:
    run_id: str
    video_path: Path
    output_root: Path
    start_seconds: float
    end_seconds: float
    fps: float
    width: int

    @property
    def run_dir(self) -> Path:
        return self.output_root / self.run_id

    @property
    def image_dir(self) -> Path:
        return self.run_dir / "images"

    @property
    def ledger_path(self) -> Path:
        return self.run_dir / "snapshots.csv"

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / "run.json"


def validate_snapshot_ledger(path: str | Path) -> dict[str, object]:
    """Validate a snapshot ledger without modifying it."""
    ledger = Path(path)
    run_dir = ledger.parent
    required = ("snapshot_id", "round_id", "honba", "scene_type", "video_time", "image_path")
    errors: list[str] = []
    rows: list[dict[str, str]] = []
    if not ledger.is_file():
        return {"valid": False, "rowCount": 0, "errors": [f"ledger not found: {ledger}"]}
    with ledger.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [field for field in required if field not in (reader.fieldnames or [])]
        if missing:
            errors.append(f"missing columns: {', '.join(missing)}")
        rows = list(reader)
    seen: set[str] = set()
    previous_time: float | None = None
    for index, row in enumerate(rows, start=2):
        snapshot_id = row.get("snapshot_id", "")
        if snapshot_id in seen:
            errors.append(f"row {index}: duplicate snapshot_id: {snapshot_id}")
        seen.add(snapshot_id)
        try:
            timestamp = float(row.get("video_time", ""))
        except ValueError:
            errors.append(f"row {index}: invalid video_time")
            timestamp = None
        if timestamp is not None and previous_time is not None and timestamp <= previous_time:
            errors.append(f"row {index}: video_time is not strictly increasing")
        if timestamp is not None:
            previous_time = timestamp
        image_path = row.get("image_path", "")
        if not image_path or not (run_dir / image_path).is_file():
            errors.append(f"row {index}: image_path does not exist: {image_path}")
    return {
        "valid": not errors,
        "ledger": str(ledger.resolve()),
        "rowCount": len(rows),
        "errors": errors,
    }


def build_run_id(start_seconds: float, end_seconds: float, fps: float) -> str:
    def compact(value: float) -> str:
        return f"{value:.3f}".replace(".", "p")

    fps_text = f"{fps:g}".replace(".", "p")
    return f"run_{compact(start_seconds)}_{compact(end_seconds)}_fps{fps_text}"


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["snapshot_id", "round_id", "honba", "scene_type", "video_time", "image_path"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_snapshot_pipeline(
    video_path: str | Path,
    output_root: str | Path,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    fps: float = 8.0,
    width: int = 960,
    round_id: str = "",
    force: bool = False,
) -> SnapshotRun:
    video = Path(video_path)
    if start_seconds < 0:
        raise ValueError("start_seconds must be non-negative")
    if fps <= 0 or fps > 60:
        raise ValueError("fps must be between zero and 60")
    if width < 320:
        raise ValueError("width must be at least 320 pixels")

    source = probe_video(video, calculate_hash=True)
    end = source.duration_seconds if end_seconds is None else end_seconds
    if end <= start_seconds or end > source.duration_seconds + 0.1:
        raise ValueError("end_seconds must be after start and within the video")

    run = SnapshotRun(
        run_id=build_run_id(start_seconds, end, fps),
        video_path=video,
        output_root=Path(output_root),
        start_seconds=start_seconds,
        end_seconds=end,
        fps=fps,
        width=width,
    )
    if run.run_dir.exists() and not force:
        raise FileExistsError(f"snapshot run already exists: {run.run_dir}; use --force")
    if force and run.run_dir.exists():
        for child in run.run_dir.rglob("*"):
            if child.is_file():
                child.unlink()
    run.image_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_seconds:.6f}", "-i", str(video),
            "-t", f"{end - start_seconds:.6f}",
            "-vf", f"fps={fps},scale={width}:-2", "-q:v", "3",
            str(run.image_dir / "frame_%08d.jpg"),
        ],
        check=True,
    )
    images = sorted(run.image_dir.glob("frame_*.jpg"))
    if not images:
        raise RuntimeError("ffmpeg produced no snapshots")

    rows: list[dict[str, str]] = []
    for index, image in enumerate(images):
        timestamp = start_seconds + index / fps
        timestamp_text = f"{timestamp:010.3f}"
        target = image.with_name(f"t_{timestamp_text}.jpg")
        image.rename(target)
        rows.append({
            "snapshot_id": f"{run.run_id}:{int(round(timestamp * 1000)):012d}",
            "round_id": round_id,
            "honba": "",
            "scene_type": "unknown",
            "video_time": f"{timestamp:.3f}",
            "image_path": target.relative_to(run.run_dir).as_posix(),
        })

    run.manifest_path.write_text(
        json.dumps({
            "schemaVersion": 1,
            "artifactType": "snapshot_run",
            "runId": run.run_id,
            "video": str(video.resolve()),
            "videoSha256": source.sha256,
            "startSeconds": start_seconds,
            "endSeconds": end,
            "fps": fps,
            "width": width,
            "frameCount": len(rows),
            "manualLabelsUsed": False,
            "automaticEvaluationEligible": True,
            "goalDecisionEligible": True,
            "ledgerRowCount": len(rows),
            "allLedgerImagePathsExist": all(
                (run.run_dir / row["image_path"]).is_file() for row in rows
            ),
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(run.ledger_path, rows)
    return run
