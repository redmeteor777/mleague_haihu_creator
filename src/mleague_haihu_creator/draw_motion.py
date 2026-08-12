from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .action_scan import (
    _signature,
    camera_visual_distance,
    extract_action_interval_frames,
)
from .artifacts import write_json_atomic
from .scene_scan import analyze_frame


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _crop(rgb: np.ndarray, roi: tuple[float, float, float, float]) -> np.ndarray:
    height, width = rgb.shape[:2]
    left, top, right, bottom = roi
    return rgb[
        max(0, int(round(top * height))) : min(height, int(round(bottom * height))),
        max(0, int(round(left * width))) : min(width, int(round(right * width))),
    ]


def _motion_score(before: np.ndarray, after: np.ndarray) -> float:
    delta = np.abs(
        _crop(after, (0.05, 0.04, 0.95, 0.52)).astype(np.int16)
        - _crop(before, (0.05, 0.04, 0.95, 0.52)).astype(np.int16)
    )
    # A moved hand is broad and chromatic.  Counting pixels whose largest
    # channel changed avoids interpreting codec noise as a physical action.
    return float(np.mean(np.max(delta, axis=2) >= 24))


def build_draw_search_windows(
    discard_motions: Mapping[str, Any],
    call_brackets: Mapping[str, Any],
    *,
    round_start_seconds: float,
    round_end_seconds: float,
    terminal_kind: str,
) -> list[dict[str, Any]]:
    """Derive where draw acquisition may occur without claiming observation.

    A caller's immediate discard starts with a call, not a live-wall draw.  All
    other discard-ending turns receive one search window.  A tsumo terminal
    receives a final window after the last discard.  These are search bounds,
    never inferred draw events.
    """

    if discard_motions.get("manualLabelsUsed") is not False:
        raise ValueError("discard motion artifact must forbid manual labels")
    if call_brackets.get("manualLabelsUsed") is not False:
        raise ValueError("call bracket artifact must forbid manual labels")

    caller_discards = {
        str(value["callerDiscardEventRef"])
        for value in call_brackets.get("events", [])
        if value.get("status") == "bracketed"
        and value.get("callerDiscardEventRef") is not None
    }
    discards = sorted(
        discard_motions.get("events", []),
        key=lambda value: float(value["timestampSeconds"]),
    )
    windows: list[dict[str, Any]] = []
    previous = float(round_start_seconds)
    for discard in discards:
        evidence_times = [
            float(value["timestampSeconds"])
            for value in discard.get("evidence", [])
            if value.get("timestampSeconds") is not None
        ]
        action_time = float(discard["timestampSeconds"])
        # Do not let the current discard motion or the preceding discard's
        # confirmation frames masquerade as a draw.  The search interval is
        # the open gap between those two evidence envelopes.
        end = min(evidence_times, default=action_time)
        ref = str(discard["eventRef"])
        if ref not in caller_discards and end > previous:
            windows.append(
                {
                    "windowRef": f"draw-window-{len(windows) + 1:04d}",
                    "startSeconds": previous,
                    "endSeconds": end,
                    "endingDiscardEventRef": ref,
                    "terminal": False,
                }
            )
        previous = max(evidence_times, default=action_time)
    if terminal_kind == "tsumo" and round_end_seconds > previous:
        windows.append(
            {
                "windowRef": f"draw-window-{len(windows) + 1:04d}",
                "startSeconds": previous,
                "endSeconds": float(round_end_seconds),
                "endingDiscardEventRef": None,
                "terminal": True,
            }
        )
    return windows


def detect_draw_motion_candidates(
    action_index: Mapping[str, Any],
    *,
    action_index_path: str | Path,
    discard_motions: Mapping[str, Any],
    call_brackets: Mapping[str, Any],
    terminal_kind: str,
    motion_threshold: float = 0.035,
) -> dict[str, Any]:
    """Find image-observed draw-motion candidates inside rule-derived bounds.

    A window is counted as detected only when three chronological frames from
    one uninterrupted table shot contain a threshold-crossing upper-table
    motion.  Merely having a non-call turn does not create a draw event.
    """

    frames = list(action_index.get("frames", []))
    if not frames:
        raise ValueError("action index contains no frames")
    round_start = min(float(value["timestampSeconds"]) for value in frames)
    round_end = max(float(value["timestampSeconds"]) for value in frames)
    windows = build_draw_search_windows(
        discard_motions,
        call_brackets,
        round_start_seconds=round_start,
        round_end_seconds=round_end,
        terminal_kind=terminal_kind,
    )
    root = Path(action_index_path).parent
    events: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    for window in windows:
        grouped: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
        for frame in frames:
            timestamp = float(frame["timestampSeconds"])
            if not (window["startSeconds"] < timestamp < window["endSeconds"]):
                continue
            if frame.get("sceneClass") != "table":
                continue
            shot_id = frame.get("shotId")
            camera_class = frame.get("cameraClass")
            if shot_id is None or camera_class is None:
                continue
            grouped[(int(shot_id), int(camera_class))].append(frame)

        candidates: list[tuple[float, float, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = []
        for values in grouped.values():
            values.sort(key=lambda value: float(value["timestampSeconds"]))
            if len(values) < 3:
                continue
            images = [_rgb(root / str(value["image"])) for value in values]
            for index in range(1, len(values) - 1):
                score = _motion_score(images[index - 1], images[index])
                if score < motion_threshold:
                    continue
                candidates.append(
                    (
                        float(values[index]["timestampSeconds"]),
                        score,
                        values[index - 1],
                        values[index],
                        values[index + 1],
                    )
                )
                # Keep the first threshold crossing in each uninterrupted shot;
                # later motion usually belongs to hand arrangement or discard.
                break

        if not candidates:
            misses.append({**window, "reason": "no_observed_motion_triplet"})
            continue
        candidates.sort(key=lambda value: value[0])
        timestamp, score, before, action, after = candidates[0]
        events.append(
            {
                "eventRef": f"draw-candidate-{len(events) + 1:04d}",
                "kind": "draw",
                "drawSource": "normal",
                "timestampSeconds": timestamp,
                "actorCandidates": [0, 1, 2, 3],
                "observationStatus": "candidate",
                "searchWindowRef": window["windowRef"],
                "endingDiscardEventRef": window["endingDiscardEventRef"],
                "terminal": window["terminal"],
                "motionScore": round(score, 6),
                "shotId": int(action["shotId"]),
                "cameraClass": int(action["cameraClass"]),
                "evidence": [
                    {
                        "role": role,
                        "image": str(value["image"]),
                        "timestampSeconds": float(value["timestampSeconds"]),
                    }
                    for role, value in (
                        ("before", before),
                        ("action", action),
                        ("after", after),
                    )
                ],
                "evidenceComplete": True,
            }
        )

    caller_supplied_terminal = terminal_kind != "unknown"
    return {
        "schemaVersion": 1,
        "artifactType": "automatic_draw_motion_candidates",
        "roundId": action_index.get("roundId"),
        "sourceActionScan": str(Path(action_index_path)),
        "detectorConfiguration": {
            "motionThreshold": motion_threshold,
            "motionRoi": [0.05, 0.04, 0.95, 0.52],
            "selection": "first_threshold_crossing_per_shot_then_earliest_in_window",
        },
        "events": events,
        "missedWindows": misses,
        "summary": {
            "expectedWindowCount": len(windows),
            "candidateCount": len(events),
            "missedWindowCount": len(misses),
            "threeRoleEvidenceCount": len(events),
            # Count agreement is not pickup classification.  Keep this stage
            # explicitly non-promotable until wall contact/tile transport is
            # classified by image evidence.
            "status": "candidates_only" if events else "incomplete",
            "automaticallyPromotableCount": 0,
        },
        "limitations": [
            "motion candidates are not yet classified as hand-to-wall tile pickup",
            "actor identity is intentionally unresolved",
            "a search window without image motion remains missing and is never inferred",
        ],
        "terminalKindInput": {
            "value": terminal_kind,
            "source": "caller_parameter",
            "automaticArtifactRef": None,
        },
        "manualLabelsUsed": caller_supplied_terminal,
        "automaticEvaluationEligible": not caller_supplied_terminal,
    }


def write_draw_motion_candidates(
    action_index: Mapping[str, Any],
    *,
    action_index_path: str | Path,
    discard_motions: Mapping[str, Any],
    call_brackets: Mapping[str, Any],
    terminal_kind: str,
    output_path: str | Path,
    motion_threshold: float = 0.035,
) -> Path:
    return write_json_atomic(
        output_path,
        detect_draw_motion_candidates(
            action_index,
            action_index_path=action_index_path,
            discard_motions=discard_motions,
            call_brackets=call_brackets,
            terminal_kind=terminal_kind,
            motion_threshold=motion_threshold,
        ),
    )


def _split_paths_at_camera_cuts(
    paths: list[Path], *, cut_threshold: float
) -> list[list[Path]]:
    if not paths:
        return []
    images = [_rgb(path) for path in paths]
    signatures = [_signature(value) for value in images]
    table = [
        analyze_frame(index, float(index), path).scene_class == "table"
        for index, path in enumerate(paths)
    ]
    result: list[list[Path]] = []
    current: list[Path] = []
    previous_table_index: int | None = None
    for index, path in enumerate(paths):
        if not table[index]:
            if current:
                result.append(current)
                current = []
            previous_table_index = None
            continue
        changed = (
            previous_table_index is not None
            and camera_visual_distance(
                signatures[previous_table_index], signatures[index]
            )
            > cut_threshold
        )
        if changed and current:
            result.append(current)
            current = []
        current.append(path)
        previous_table_index = index
    if current:
        result.append(current)
    return result


def refine_missing_draw_motion_windows(
    video_path: str | Path,
    coarse_artifact: Mapping[str, Any],
    *,
    output_dir: str | Path,
    fps: float = 30.0,
    width: int = 640,
    motion_threshold: float = 0.035,
    cut_threshold: float = 0.20,
    force: bool = False,
) -> dict[str, Any]:
    """Fine-scan only coarse windows that contained no motion triplet."""

    if coarse_artifact.get("manualLabelsUsed") is not False:
        raise ValueError("coarse draw artifact must forbid manual labels")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    events: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for window in coarse_artifact.get("missedWindows", []):
        window_ref = str(window["windowRef"])
        start = float(window["startSeconds"])
        end = float(window["endSeconds"])
        paths, _ = extract_action_interval_frames(
            video_path,
            root / window_ref / "frames",
            start_seconds=start,
            end_seconds=end,
            fps=fps,
            width=width,
            force=force,
        )
        candidates: list[tuple[int, float, Path, Path, Path]] = []
        path_index = {path: index for index, path in enumerate(paths)}
        for segment in _split_paths_at_camera_cuts(
            paths, cut_threshold=cut_threshold
        ):
            if len(segment) < 3:
                continue
            images = [_rgb(path) for path in segment]
            for index in range(1, len(segment) - 1):
                score = _motion_score(images[index - 1], images[index])
                if score < motion_threshold:
                    continue
                candidates.append(
                    (
                        path_index[segment[index]],
                        score,
                        segment[index - 1],
                        segment[index],
                        segment[index + 1],
                    )
                )
                break
        if not candidates:
            unresolved.append({**window, "reason": "no_fine_motion_triplet"})
            continue
        frame_index, score, before, action, after = min(
            candidates, key=lambda value: value[0]
        )
        timestamp = start + frame_index / fps
        events.append(
            {
                "eventRef": f"draw-refined-{len(events) + 1:04d}",
                "kind": "draw",
                "drawSource": "normal",
                "timestampSeconds": round(timestamp, 6),
                "actorCandidates": [0, 1, 2, 3],
                "observationStatus": "candidate",
                "searchWindowRef": window_ref,
                "endingDiscardEventRef": window.get("endingDiscardEventRef"),
                "terminal": bool(window.get("terminal")),
                "motionScore": round(score, 6),
                "evidence": [
                    {
                        "role": role,
                        "image": str(path),
                        "timestampSeconds": round(
                            start + path_index[path] / fps, 6
                        ),
                    }
                    for role, path in (
                        ("before", before),
                        ("action", action),
                        ("after", after),
                    )
                ],
                "evidenceComplete": True,
            }
        )
    return {
        "schemaVersion": 1,
        "artifactType": "automatic_draw_motion_refinement_candidates",
        "roundId": coarse_artifact.get("roundId"),
        "sourceCoarseArtifactType": coarse_artifact.get("artifactType"),
        "events": events,
        "unresolvedWindows": unresolved,
        "summary": {
            "inputMissedWindowCount": len(coarse_artifact.get("missedWindows", [])),
            "recoveredCandidateCount": len(events),
            "unresolvedWindowCount": len(unresolved),
            "automaticallyPromotableCount": 0,
            "status": "candidates_only" if events else "incomplete",
        },
        "limitations": [
            "fine motion is not yet classified as wall contact and tile transport"
        ],
        "manualLabelsUsed": False,
    }


def write_refined_missing_draw_motion_windows(
    video_path: str | Path,
    coarse_artifact: Mapping[str, Any],
    *,
    output_dir: str | Path,
    output_path: str | Path,
    fps: float = 30.0,
    width: int = 640,
    motion_threshold: float = 0.035,
    cut_threshold: float = 0.20,
    force: bool = False,
) -> Path:
    return write_json_atomic(
        output_path,
        refine_missing_draw_motion_windows(
            video_path,
            coarse_artifact,
            output_dir=output_dir,
            fps=fps,
            width=width,
            motion_threshold=motion_threshold,
            cut_threshold=cut_threshold,
            force=force,
        ),
    )
