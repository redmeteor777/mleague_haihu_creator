from __future__ import annotations

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from .domain import VideoSource
from .errors import VideoProbeError


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _float_rate(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None


def _duration(probe: dict[str, Any], stream: dict[str, Any]) -> float:
    for value in (probe.get("format", {}).get("duration"), stream.get("duration")):
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    raise VideoProbeError("ffprobe did not report video duration")


def probe_video(path: str | Path, *, calculate_hash: bool = True) -> VideoSource:
    video_path = Path(path)
    if not video_path.is_file():
        raise VideoProbeError(f"video file does not exist: {video_path}")
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise VideoProbeError("ffprobe is not installed or not on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise VideoProbeError(
            f"ffprobe failed for {video_path}: {exc.stderr.strip()}"
        ) from exc
    try:
        probe = json.loads(completed.stdout)
        stream = next(item for item in probe["streams"] if item.get("codec_type") == "video")
    except (json.JSONDecodeError, KeyError, StopIteration) as exc:
        raise VideoProbeError(f"no readable video stream in {video_path}") from exc

    rate_raw = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    return VideoSource(
        path=video_path,
        sha256=sha256_file(video_path) if calculate_hash else "",
        size_bytes=video_path.stat().st_size,
        duration_seconds=_duration(probe, stream),
        width=int(stream["width"]),
        height=int(stream["height"]),
        frame_rate=_float_rate(rate_raw),
        frame_rate_raw=rate_raw,
        time_base=stream.get("time_base"),
        codec_name=stream.get("codec_name"),
        format_name=probe.get("format", {}).get("format_name"),
    )
