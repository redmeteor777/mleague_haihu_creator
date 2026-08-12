from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .artifacts import write_json_atomic
from .scene_scan import SceneScanError, _run, analyze_frame


@dataclass
class ActionScanFrame:
    index: int
    timestamp_seconds: float
    image_path: Path
    scene_class: str
    visual_signature: np.ndarray
    camera_signature: np.ndarray | None = None
    identity_signature: np.ndarray | None = None
    shot_id: int | None = None
    camera_class: int | None = None

    def to_dict(self, root: Path) -> dict[str, Any]:
        try:
            image = self.image_path.relative_to(root).as_posix()
        except ValueError:
            image = self.image_path.as_posix()
        return {
            "index": self.index,
            "timestampSeconds": round(self.timestamp_seconds, 6),
            "image": image,
            "sceneClass": self.scene_class,
            "shotId": self.shot_id,
            "cameraClass": self.camera_class,
        }


def _signature(rgb: np.ndarray) -> np.ndarray:
    reduced = cv2.resize(rgb, (32, 18), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(reduced, cv2.COLOR_RGB2HSV).astype(np.float32)


def _roi_signature(
    rgb: np.ndarray,
    box: tuple[float, float, float, float],
) -> np.ndarray:
    left, top, right, bottom = box
    if not (
        0.0 <= left < right <= 1.0
        and 0.0 <= top < bottom <= 1.0
    ):
        raise ValueError("identity cut ROI must be inside the normalized frame")
    height, width = rgb.shape[:2]
    crop = rgb[
        round(top * height) : round(bottom * height),
        round(left * width) : round(right * width),
    ]
    if crop.size == 0:
        raise ValueError("identity cut ROI produced an empty crop")
    return _signature(crop)


def _masked_signature(
    rgb: np.ndarray,
    boxes: tuple[tuple[float, float, float, float], ...],
) -> np.ndarray:
    masked = rgb.copy()
    height, width = masked.shape[:2]
    for left, top, right, bottom in boxes:
        masked[
            round(top * height) : round(bottom * height),
            round(left * width) : round(right * width),
        ] = 0
    return _signature(masked)


def _camera_class_signature(
    rgb: np.ndarray,
    *,
    class_roi: tuple[float, float, float, float] | None,
    ignore_rois: tuple[tuple[float, float, float, float], ...],
    identity_roi: tuple[float, float, float, float] | None,
) -> np.ndarray:
    if class_roi is not None:
        base = _roi_signature(rgb, class_roi)
    elif ignore_rois:
        base = _masked_signature(rgb, ignore_rois)
    else:
        base = _signature(rgb)
    if identity_roi is None:
        return base
    return np.concatenate([base, _roi_signature(rgb, identity_roi)], axis=0)


def camera_visual_distance(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError("camera signatures must have the same shape")
    hue = np.abs(left[:, :, 0] - right[:, :, 0])
    hue = np.minimum(hue, 180.0 - hue) / 90.0
    saturation = np.abs(left[:, :, 1] - right[:, :, 1]) / 255.0
    value = np.abs(left[:, :, 2] - right[:, :, 2]) / 255.0
    return float(np.mean(0.20 * hue + 0.25 * saturation + 0.55 * value))


def assign_camera_shots_and_classes(
    frames: list[ActionScanFrame],
    *,
    cut_threshold: float = 0.12,
    camera_class_threshold: float = 0.10,
    identity_cut_threshold: float = 0.08,
) -> None:
    """Segment sequential shots, then group recurring table camera presets.

    A shot ID is temporal and never reused.  A camera class may recur after a
    cut.  The class is only a visual preset candidate; no seat or ROI is
    assigned until a reviewed broadcast profile maps that class.
    """

    if not 0.0 < cut_threshold <= 1.0:
        raise ValueError("cut_threshold must be between zero and one")
    if not 0.0 < camera_class_threshold <= 1.0:
        raise ValueError("camera_class_threshold must be between zero and one")
    if not 0.0 < identity_cut_threshold <= 1.0:
        raise ValueError("identity_cut_threshold must be between zero and one")
    if not frames:
        return

    shots: list[list[ActionScanFrame]] = []
    for frame in frames:
        if not shots:
            shots.append([frame])
            continue
        previous = shots[-1][-1]
        identity_changed = (
            frame.identity_signature is not None
            and previous.identity_signature is not None
            and camera_visual_distance(
                frame.identity_signature,
                previous.identity_signature,
            )
            > identity_cut_threshold
        )
        changed = (
            frame.scene_class != previous.scene_class
            or camera_visual_distance(
                frame.visual_signature, previous.visual_signature
            )
            > cut_threshold
            or identity_changed
        )
        if changed:
            shots.append([frame])
        else:
            shots[-1].append(frame)

    class_members: list[list[np.ndarray]] = []
    for shot_id, shot in enumerate(shots, start=1):
        for frame in shot:
            frame.shot_id = shot_id
        if shot[0].scene_class != "table":
            continue
        representative = np.median(
            np.stack(
                [
                    value.camera_signature
                    if value.camera_signature is not None
                    else value.visual_signature
                    for value in shot
                ]
            ),
            axis=0,
        ).astype(np.float32)
        prototypes = [
            np.median(np.stack(values), axis=0).astype(np.float32)
            for values in class_members
        ]
        if prototypes:
            distances = [
                camera_visual_distance(representative, prototype)
                for prototype in prototypes
            ]
            best = int(np.argmin(distances))
        else:
            distances = []
            best = -1
        if best < 0 or distances[best] > camera_class_threshold:
            class_members.append([representative])
            camera_class = len(class_members)
        else:
            class_members[best].append(representative)
            camera_class = best + 1
        for frame in shot:
            frame.camera_class = camera_class


def _extraction_spec(
    video_path: str | Path,
    *,
    start_seconds: float,
    end_seconds: float,
    fps: float,
    width: int,
) -> dict[str, Any]:
    return {
        "video": str(Path(video_path).resolve()),
        "startSeconds": round(start_seconds, 6),
        "endSeconds": round(end_seconds, 6),
        "fps": fps,
        "width": width,
    }


def extract_action_interval_frames(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    start_seconds: float,
    end_seconds: float,
    fps: float,
    width: int = 960,
    force: bool = False,
) -> tuple[list[Path], dict[str, Any]]:
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("action scan interval must have positive duration")
    if fps <= 0 or fps > 30:
        raise ValueError("action scan fps must be between zero and 30")
    if width < 320:
        raise ValueError("action scan width must be at least 320 pixels")

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    metadata_path = target / "extraction.json"
    expected = _extraction_spec(
        video_path,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        fps=fps,
        width=width,
    )
    existing = sorted(target.glob("frame_*.jpg"))
    if force:
        for path in existing:
            path.unlink()
        existing = []
        if metadata_path.exists():
            metadata_path.unlink()
    elif existing:
        if not metadata_path.exists():
            raise SceneScanError(
                "existing action frames have no extraction metadata; rerun with --force"
            )
        actual = json.loads(metadata_path.read_text(encoding="utf-8"))
        if actual != expected:
            raise SceneScanError(
                "existing action frames use different video/interval/fps/width; "
                "rerun with --force"
            )

    if not existing:
        duration = end_seconds - start_seconds
        _run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_seconds:.6f}",
                "-i",
                str(video_path),
                "-t",
                f"{duration:.6f}",
                "-vf",
                f"fps={fps},scale={width}:-2",
                "-q:v",
                "3",
                str(target / "frame_%06d.jpg"),
            ],
            "failed to extract fixed-fps action frames",
        )
        existing = sorted(target.glob("frame_*.jpg"))
        if not existing:
            raise SceneScanError("ffmpeg returned no action frames")
        write_json_atomic(metadata_path, expected)
    return existing, expected


def scan_action_interval(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    round_id: str,
    start_seconds: float,
    end_seconds: float,
    fps: float,
    width: int = 960,
    force: bool = False,
    cut_threshold: float = 0.12,
    camera_class_threshold: float = 0.10,
    identity_cut_roi: tuple[float, float, float, float] | None = None,
    camera_class_roi: tuple[float, float, float, float] | None = None,
    camera_class_ignore_rois: tuple[
        tuple[float, float, float, float], ...
    ] = (),
    identity_cut_threshold: float = 0.08,
    player_panel_score_rois: tuple[
        tuple[float, float, float, float], ...
    ]
    | None = None,
    player_panel_accent_rois: tuple[
        tuple[float, float, float, float], ...
    ]
    | None = None,
    minimum_panel_presence_score: float = 0.80,
    minimum_player_panel_accent_fraction: float = 0.20,
    minimum_table_green_fraction: float = 0.18,
    minimum_panel_table_green_fraction: float = 0.08,
    minimum_table_green_grid_coverage: float = 0.50,
) -> Path:
    output_root = Path(output_dir)
    paths, extraction = extract_action_interval_frames(
        video_path,
        output_root / "frames",
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        fps=fps,
        width=width,
        force=force,
    )
    frames = []
    for index, path in enumerate(paths):
        timestamp = start_seconds + index / fps
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        analyzed = analyze_frame(
            index,
            timestamp,
            path,
            player_panel_score_rois=player_panel_score_rois,
            player_panel_accent_rois=player_panel_accent_rois,
            minimum_panel_presence_score=minimum_panel_presence_score,
            minimum_player_panel_accent_fraction=(
                minimum_player_panel_accent_fraction
            ),
            minimum_table_green_fraction=minimum_table_green_fraction,
            minimum_panel_table_green_fraction=(
                minimum_panel_table_green_fraction
            ),
            minimum_table_green_grid_coverage=(
                minimum_table_green_grid_coverage
            ),
        )
        frames.append(
            ActionScanFrame(
                index=index,
                timestamp_seconds=timestamp,
                image_path=path,
                scene_class=analyzed.scene_class,
                visual_signature=_signature(rgb),
                camera_signature=(
                    _camera_class_signature(
                        rgb,
                        class_roi=camera_class_roi,
                        ignore_rois=camera_class_ignore_rois,
                        identity_roi=identity_cut_roi,
                    )
                    if analyzed.scene_class == "table"
                    and (
                        camera_class_roi is not None
                        or camera_class_ignore_rois
                        or identity_cut_roi is not None
                    )
                    else None
                ),
                identity_signature=(
                    _roi_signature(rgb, identity_cut_roi)
                    if identity_cut_roi is not None
                    and analyzed.scene_class == "table"
                    else None
                ),
            )
        )
    assign_camera_shots_and_classes(
        frames,
        cut_threshold=cut_threshold,
        camera_class_threshold=camera_class_threshold,
        identity_cut_threshold=identity_cut_threshold,
    )
    camera_counts: dict[str, int] = {}
    for frame in frames:
        if frame.camera_class is None:
            continue
        key = f"camera-{frame.camera_class:02d}"
        camera_counts[key] = camera_counts.get(key, 0) + 1
    result = {
        "schemaVersion": 1,
        "artifactType": "action_scan_index",
        "roundId": round_id,
        "sampling": {
            **extraction,
            "timestampMeaning": (
                "nominal fixed-fps output grid; representative source frame "
                "may differ by up to half a sampling interval"
            ),
            "timestampUncertaintySeconds": round(0.5 / fps, 6),
        },
        "thresholds": {
            "cut": cut_threshold,
            "cameraClass": camera_class_threshold,
            "identityCut": identity_cut_threshold,
            "identityCutRoi": (
                list(identity_cut_roi) if identity_cut_roi is not None else None
            ),
            "cameraClassRoi": (
                list(camera_class_roi) if camera_class_roi is not None else None
            ),
            "cameraClassIgnoreRois": [
                list(value) for value in camera_class_ignore_rois
            ],
        },
        "summary": {
            "frameCount": len(frames),
            "shotCount": len(
                {value.shot_id for value in frames if value.shot_id is not None}
            ),
            "cameraClassCount": len(camera_counts),
            "cameraFrameCounts": camera_counts,
            "sceneFrameCounts": {
                scene: sum(value.scene_class == scene for value in frames)
                for scene in ("table", "cutaway", "non_match")
            },
            "status": "observed",
            "reason": (
                "automatic scene and camera-class candidates generated; "
                "actor identity and discard correctness are not asserted"
            ),
        },
        "frames": [value.to_dict(output_root) for value in frames],
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": False,
    }
    output_path = output_root / "action_scan.json"
    write_json_atomic(output_path, result)
    return output_path
