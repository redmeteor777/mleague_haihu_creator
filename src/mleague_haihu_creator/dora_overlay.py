from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DoraOverlayProfile:
    """Geometry and thresholds for the 2025-26 top-left dora overlay.

    Coordinates are normalized so the detector works on both 960x540 scan
    frames and the original 1920x1080 broadcast.  This profile is deliberately
    season-specific; it must not silently be reused after an overlay redesign.
    """

    profile_id: str = "m_league_2025_26"
    first_slot_left: float = 0.227
    slot_step: float = 0.03125
    slot_width: float = 0.025
    slot_top: float = 0.041
    slot_bottom: float = 0.107
    bright_threshold: int = 180
    occupied_fraction: float = 0.36
    minimum_run_frames: int = 5
    baseline_window_frames: int = 20
    maximum_baseline_fraction: float = 0.30

    def __post_init__(self) -> None:
        if self.profile_id != "m_league_2025_26":
            raise ValueError("unsupported dora overlay profile")
        if not 0 < self.slot_width < 1 or not 0 < self.slot_step < 1:
            raise ValueError("slot geometry must use normalized coordinates")
        if not 0 <= self.bright_threshold <= 255:
            raise ValueError("bright threshold must be an 8-bit value")
        if self.minimum_run_frames < 1 or self.baseline_window_frames < 1:
            raise ValueError("frame windows must be positive")


@dataclass(frozen=True)
class DoraIndicatorIncrease:
    from_count: int
    to_count: int
    frame_index: int
    timestamp_seconds: float
    occupancy_score: float
    evidence_paths: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fromCount": self.from_count,
            "toCount": self.to_count,
            "frameIndex": self.frame_index,
            "timestampSeconds": round(self.timestamp_seconds, 6),
            "occupancyScore": round(self.occupancy_score, 6),
            "evidencePaths": list(self.evidence_paths),
        }


def _slot_crop(
    gray: np.ndarray, slot_number: int, profile: DoraOverlayProfile
) -> np.ndarray:
    if slot_number < 1:
        raise ValueError("slot number must be positive")
    height, width = gray.shape
    left = profile.first_slot_left + (slot_number - 1) * profile.slot_step
    x0 = max(0, min(width - 1, round(left * width)))
    x1 = max(x0 + 1, min(width, round((left + profile.slot_width) * width)))
    y0 = max(0, min(height - 1, round(profile.slot_top * height)))
    y1 = max(y0 + 1, min(height, round(profile.slot_bottom * height)))
    return gray[y0:y1, x0:x1]


def dora_slot_occupancy_score(
    rgb: np.ndarray,
    slot_number: int,
    *,
    profile: DoraOverlayProfile = DoraOverlayProfile(),
) -> float:
    """Estimate whether a dora-indicator graphic occupies one overlay slot.

    The score is intentionally a primitive observable, not a tile
    classification.  Camera cuts can create isolated false positives, so an
    increase is emitted only after a sustained run and a low preceding
    baseline.
    """

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape HxWx3")
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    crop = _slot_crop(gray, slot_number, profile)
    return float(np.mean(crop >= profile.bright_threshold))


def detect_dora_indicator_increases(
    frames: Sequence[np.ndarray],
    *,
    start_seconds: float,
    fps: float,
    initial_count: int = 1,
    maximum_count: int = 5,
    paths: Sequence[str] | None = None,
    profile: DoraOverlayProfile = DoraOverlayProfile(),
) -> tuple[DoraIndicatorIncrease, ...]:
    if fps <= 0:
        raise ValueError("fps must be positive")
    if initial_count < 0 or maximum_count <= initial_count:
        raise ValueError("invalid dora indicator count range")
    if paths is not None and len(paths) != len(frames):
        raise ValueError("paths and frames must have the same length")

    results: list[DoraIndicatorIncrease] = []
    search_from = profile.baseline_window_frames
    for slot in range(initial_count + 1, maximum_count + 1):
        scores = [
            dora_slot_occupancy_score(frame, slot, profile=profile)
            for frame in frames
        ]
        found: int | None = None
        last_start = len(scores) - profile.minimum_run_frames + 1
        for index in range(search_from, max(search_from, last_start)):
            run = scores[index : index + profile.minimum_run_frames]
            baseline = scores[
                max(0, index - profile.baseline_window_frames) : index
            ]
            if (
                len(run) == profile.minimum_run_frames
                and min(run) >= profile.occupied_fraction
                and baseline
                and float(np.median(baseline)) <= profile.maximum_baseline_fraction
            ):
                found = index
                break
        if found is None:
            break
        evidence = ()
        if paths is not None:
            evidence = tuple(
                paths[found : found + profile.minimum_run_frames]
            )
        results.append(
            DoraIndicatorIncrease(
                from_count=slot - 1,
                to_count=slot,
                frame_index=found,
                timestamp_seconds=start_seconds + found / fps,
                occupancy_score=float(
                    np.median(scores[found : found + profile.minimum_run_frames])
                ),
                evidence_paths=evidence,
            )
        )
        search_from = found + profile.minimum_run_frames
    return tuple(results)


def scan_dora_indicator_directory(
    frame_paths: Iterable[str | Path],
    *,
    start_seconds: float,
    fps: float,
    initial_count: int = 1,
    profile: DoraOverlayProfile = DoraOverlayProfile(),
) -> dict[str, Any]:
    paths = tuple(Path(value) for value in frame_paths)
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(np.asarray(image.convert("RGB")))
    increases = detect_dora_indicator_increases(
        frames,
        start_seconds=start_seconds,
        fps=fps,
        initial_count=initial_count,
        paths=tuple(path.as_posix() for path in paths),
        profile=profile,
    )
    return {
        "schemaVersion": 1,
        "artifactType": "dora_indicator_increases",
        "profileId": profile.profile_id,
        "sampling": {
            "startSeconds": start_seconds,
            "fps": fps,
            "frameCount": len(paths),
        },
        "initialCount": initial_count,
        "increases": [value.to_dict() for value in increases],
        "limitations": [
            "candidate trigger only; a dora-slot increase does not classify kan kind",
            "profile is valid only for the 2025-26 broadcast overlay",
        ],
    }
