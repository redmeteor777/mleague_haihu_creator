from __future__ import annotations

import json
import shutil
import subprocess
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .artifacts import write_json_atomic
from .errors import HaihuCreatorError, VideoProbeError
from .player_panel import NormalizedBox, player_panel_presence_score
from .round_overlay_ocr import read_round_overlays


class SceneScanError(HaihuCreatorError):
    pass


@dataclass
class AnalyzedFrame:
    index: int
    timestamp_seconds: float
    image_path: Path
    scene_class: str
    round_overlay_score: float
    table_green_fraction: float
    lower_player_panel_score: float = 0.0
    table_green_grid_coverage: float = 0.0
    round_label: str | None = None
    round_label_raw_text: str = ""
    round_label_evidence_image: str | None = None
    round_cluster: int | None = None
    _round_signature: np.ndarray | None = None
    _honba_signature: np.ndarray | None = None

    def to_dict(self, root: Path) -> dict[str, Any]:
        try:
            relative_path = self.image_path.relative_to(root)
        except ValueError:
            relative_path = self.image_path
        return {
            "index": self.index,
            "timestampSeconds": round(self.timestamp_seconds, 6),
            "image": relative_path.as_posix(),
            "sceneClass": self.scene_class,
            "roundOverlayScore": round(self.round_overlay_score, 4),
            "tableGreenFraction": round(self.table_green_fraction, 4),
            "lowerPlayerPanelScore": round(
                self.lower_player_panel_score, 4
            ),
            "tableGreenGridCoverage": round(
                self.table_green_grid_coverage, 4
            ),
            "roundLabel": self.round_label,
            "roundLabelRawText": self.round_label_raw_text,
            "roundLabelEvidenceImage": self.round_label_evidence_image,
            "roundCluster": self.round_cluster,
        }


def _run(command: list[str], error_context: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise VideoProbeError(f"required command is not installed: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        raise SceneScanError(f"{error_context}: {exc.stderr.strip()}") from exc


def keyframe_timestamps(video_path: str | Path) -> list[float]:
    completed = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-skip_frame",
            "nokey",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        "failed to read keyframe timestamps",
    )
    timestamps: list[float] = []
    for line in completed.stdout.splitlines():
        value = line.strip().rstrip(",")
        if not value:
            continue
        try:
            timestamps.append(float(value))
        except ValueError as exc:
            raise SceneScanError(f"invalid keyframe timestamp from ffprobe: {value!r}") from exc
    if not timestamps:
        raise SceneScanError("ffprobe returned no keyframes")
    return timestamps


def extract_keyframes(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    width: int = 960,
    force: bool = False,
) -> tuple[list[Path], list[float]]:
    if width < 320:
        raise ValueError("scan width must be at least 320 pixels")
    target = Path(output_dir)
    if target.exists() and force:
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    timestamps = keyframe_timestamps(video_path)
    existing = sorted(target.glob("frame_*.jpg"))
    if not existing:
        _run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-skip_frame",
                "nokey",
                "-i",
                str(video_path),
                "-fps_mode",
                "passthrough",
                "-vf",
                f"scale={width}:-2",
                "-q:v",
                "3",
                str(target / "frame_%06d.jpg"),
            ],
            "failed to extract scan keyframes",
        )
        existing = sorted(target.glob("frame_*.jpg"))
    if len(existing) != len(timestamps):
        raise SceneScanError(
            f"keyframe count mismatch: images={len(existing)} timestamps={len(timestamps)}; "
            "rerun with --force"
        )
    return existing, timestamps


def _rect(
    image: np.ndarray, x0: float, y0: float, x1: float, y1: float
) -> np.ndarray:
    height, width = image.shape[:2]
    left = max(0, min(width, round(x0 * width)))
    right = max(left + 1, min(width, round(x1 * width)))
    top = max(0, min(height, round(y0 * height)))
    bottom = max(top + 1, min(height, round(y1 * height)))
    return image[top:bottom, left:right]


def round_overlay_score(rgb: np.ndarray) -> float:
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    # 2025-26の左上局表示枠。座標は1920x1080に対する比率。
    parts = (
        _rect(gray, 0.034, 0.036, 0.125, 0.046),
        _rect(gray, 0.034, 0.104, 0.125, 0.113),
        _rect(gray, 0.026, 0.046, 0.034, 0.104),
        _rect(gray, 0.125, 0.046, 0.133, 0.104),
    )
    bright = sum(int(np.count_nonzero(part > 170)) for part in parts)
    size = sum(part.size for part in parts)
    return bright / size if size else 0.0


def round_signature(rgb: np.ndarray) -> np.ndarray:
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    wind = _rect(gray, 0.0375, 0.050, 0.0688, 0.101)
    number = _rect(gray, 0.0703, 0.050, 0.0943, 0.101)
    # 入力解像度差を吸収するため固定サイズへ最近傍縮小する。
    wind_image = Image.fromarray(wind).resize((30, 28), Image.Resampling.NEAREST)
    number_image = Image.fromarray(number).resize((24, 28), Image.Resampling.NEAREST)
    return np.concatenate(
        [
            (np.asarray(wind_image) > 180).ravel(),
            (np.asarray(number_image) > 180).ravel(),
        ]
    )


def honba_signature(rgb: np.ndarray) -> np.ndarray:
    """Return a background-normalized signature of the lower counter digit.

    The 2025-26 overlay uses the upper red-dot row for kyotaku and the lower
    stick row for honba.  The overlay is translucent, so an absolute brightness
    threshold is unstable across table, player and audience shots.  Normalize
    within the tight digit crop before thresholding instead.
    """
    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)
    digit = _rect(gray, 0.205, 0.076, 0.225, 0.113)
    low = float(np.percentile(digit, 10))
    high = float(np.percentile(digit, 98))
    if high - low < 8:
        normalized = np.zeros_like(digit)
    else:
        normalized = np.clip((digit - low) / (high - low), 0.0, 1.0)
    image = Image.fromarray(np.uint8(normalized * 255)).resize(
        (24, 24), Image.Resampling.BILINEAR
    )
    return np.asarray(image) >= 160


def _table_felt_mask(rgb: np.ndarray) -> np.ndarray:
    # テロップの影響を抑えるため、中央上部だけを見る。
    region = _rect(rgb, 0.10, 0.13, 0.90, 0.78).astype(np.int16)
    red = region[:, :, 0]
    green = region[:, :, 1]
    blue = region[:, :, 2]
    return (
        (green > 55)
        & (green > red + 8)
        & (green > blue + 3)
        & ((green - np.minimum(red, blue)) > 12)
    )


def table_green_fraction(rgb: np.ndarray) -> float:
    felt_like = _table_felt_mask(rgb)
    return float(np.mean(felt_like))


def table_green_grid_coverage(
    rgb: np.ndarray,
    *,
    rows: int = 2,
    columns: int = 4,
    minimum_cell_fraction: float = 0.04,
) -> float:
    """Measure whether felt-like pixels are spatially distributed.

    A green uniform can have enough green pixels to pass the global fraction
    test while containing no table at all.  Table close-ups spread felt over
    several cells, so count the fraction of grid cells with a minimal felt
    presence instead of treating one concentrated green object as a table.
    """

    if rows < 1 or columns < 1:
        raise ValueError("rows and columns must be positive")
    if not 0 <= minimum_cell_fraction <= 1:
        raise ValueError("minimum_cell_fraction must be inside 0..1")
    felt_like = _table_felt_mask(rgb)
    covered = 0
    for row in range(rows):
        top = round(row * felt_like.shape[0] / rows)
        bottom = round((row + 1) * felt_like.shape[0] / rows)
        for column in range(columns):
            left = round(column * felt_like.shape[1] / columns)
            right = round((column + 1) * felt_like.shape[1] / columns)
            cell = felt_like[top:bottom, left:right]
            if cell.size and float(np.mean(cell)) >= minimum_cell_fraction:
                covered += 1
    return covered / (rows * columns)


def analyze_frame(
    index: int,
    timestamp: float,
    path: Path,
    *,
    player_panel_score_rois: tuple[NormalizedBox, ...] | None = None,
    player_panel_accent_rois: tuple[NormalizedBox, ...] | None = None,
    minimum_panel_presence_score: float = 0.80,
    minimum_player_panel_accent_fraction: float = 0.20,
    minimum_table_green_fraction: float = 0.18,
    minimum_panel_table_green_fraction: float = 0.08,
    minimum_table_green_grid_coverage: float = 0.50,
) -> AnalyzedFrame:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    overlay = round_overlay_score(rgb)
    green = table_green_fraction(rgb)
    green_coverage = table_green_grid_coverage(rgb)
    panel_score = (
        player_panel_presence_score(
            rgb,
            score_rois=player_panel_score_rois,
            accent_rois=player_panel_accent_rois,
            minimum_accent_fraction=minimum_player_panel_accent_fraction,
        )
        if player_panel_score_rois is not None
        else 0.0
    )
    panel_valid = (
        player_panel_score_rois is None
        or panel_score >= minimum_panel_presence_score
    )
    if overlay >= 0.30:
        panel_table = (
            panel_score >= minimum_panel_presence_score
            and green >= minimum_panel_table_green_fraction
            and green_coverage >= minimum_table_green_grid_coverage
        )
        scene_class = (
            "table"
            if (
                green >= minimum_table_green_fraction
                and green_coverage >= minimum_table_green_grid_coverage
            )
            or panel_table
            else "cutaway"
        )
        # A round signature is allowed to advance round state only when the
        # configured four-player panel is present.  Pregame graphics can
        # otherwise resemble the round overlay closely enough to seed a false
        # first cluster.
        signature = round_signature(rgb) if panel_valid else None
        honba = honba_signature(rgb) if panel_valid else None
    else:
        scene_class = "non_match"
        signature = None
        honba = None
    return AnalyzedFrame(
        index=index,
        timestamp_seconds=timestamp,
        image_path=path,
        scene_class=scene_class,
        round_overlay_score=overlay,
        table_green_fraction=green,
        lower_player_panel_score=panel_score,
        table_green_grid_coverage=green_coverage,
        _round_signature=signature,
        _honba_signature=honba,
    )


def _distance(left: np.ndarray, right: np.ndarray) -> float:
    # 背景が透けるテロップなので、背景由来の追加画素に強いDice距離を使う。
    intersection = int(np.count_nonzero(left & right))
    size = int(np.count_nonzero(left)) + int(np.count_nonzero(right))
    if size == 0:
        return 0.0
    return 1.0 - (2.0 * intersection / size)


def assign_round_clusters(
    frames: list[AnalyzedFrame],
    *,
    change_threshold: float = 0.22,
    honba_change_threshold: float = 0.60,
    confirmation_frames: int = 3,
    consistency_threshold: float = 0.20,
    honba_consistency_threshold: float = 0.45,
) -> None:
    current_cluster = 0
    history: deque[np.ndarray] = deque(maxlen=9)
    honba_history: deque[np.ndarray] = deque(maxlen=9)
    pending: list[tuple[AnalyzedFrame, np.ndarray, np.ndarray | None]] = []
    prototype: np.ndarray | None = None
    honba_prototype: np.ndarray | None = None
    accepted_in_cluster = 0

    def median_signature(values: Iterable[np.ndarray]) -> np.ndarray:
        stacked = np.stack(list(values), axis=0)
        return np.mean(stacked, axis=0) >= 0.5

    def state_changed(round_value: np.ndarray, honba_value: np.ndarray | None) -> bool:
        assert prototype is not None
        if _distance(round_value, prototype) > change_threshold:
            return True
        return (
            honba_value is not None
            and honba_prototype is not None
            and _distance(honba_value, honba_prototype) > honba_change_threshold
        )

    for frame in frames:
        signature = frame._round_signature
        if signature is None:
            continue
        if not history:
            current_cluster = 1
            history.append(signature)
            prototype = signature
            if frame._honba_signature is not None:
                honba_history.append(frame._honba_signature)
                honba_prototype = frame._honba_signature
            accepted_in_cluster = 1
            frame.round_cluster = current_cluster
            continue

        assert prototype is not None
        if not state_changed(signature, frame._honba_signature):
            for pending_frame, pending_signature, pending_honba in pending:
                pending_frame.round_cluster = current_cluster
            pending.clear()
            frame.round_cluster = current_cluster
            # 初期数フレームだけで背景ノイズを平準化し、その後はテンプレートを
            # 固定する。固定しないと数字の変化へ徐々に追従してしまう。
            if accepted_in_cluster < history.maxlen:
                history.append(signature)
                if frame._honba_signature is not None:
                    honba_history.append(frame._honba_signature)
                accepted_in_cluster += 1
                prototype = median_signature(history)
                if honba_history:
                    honba_prototype = median_signature(honba_history)
            continue

        pending.append((frame, signature, frame._honba_signature))
        if len(pending) < confirmation_frames:
            continue

        candidate = median_signature(value for _, value, _ in pending)
        pending_honba_values = [
            value for _, _, value in pending if value is not None
        ]
        candidate_honba = (
            median_signature(pending_honba_values) if pending_honba_values else None
        )
        candidate_consistency = max(
            _distance(value, candidate) for _, value, _ in pending
        )
        honba_consistency = (
            max(_distance(value, candidate_honba) for value in pending_honba_values)
            if candidate_honba is not None
            else 0.0
        )
        if (
            candidate_consistency <= consistency_threshold
            and honba_consistency <= honba_consistency_threshold
            and state_changed(candidate, candidate_honba)
        ):
            current_cluster += 1
            history.clear()
            honba_history.clear()
            for pending_frame, pending_signature, pending_honba in pending:
                pending_frame.round_cluster = current_cluster
                history.append(pending_signature)
                if pending_honba is not None:
                    honba_history.append(pending_honba)
            prototype = candidate
            honba_prototype = candidate_honba
            accepted_in_cluster = len(pending)
            pending.clear()
        elif len(pending) >= confirmation_frames * 2:
            # 遷移アニメーション等の外れ値として現クラスタへ戻す。
            for pending_frame, pending_signature, pending_honba in pending:
                pending_frame.round_cluster = current_cluster
            pending.clear()

    for pending_frame, _, _ in pending:
        pending_frame.round_cluster = current_cluster or None

    # 局表示が一時的に消えるカットは、前後が同じクラスタなら補間する。
    last_seen: tuple[int, int] | None = None
    for position, frame in enumerate(frames):
        if frame.round_cluster is None:
            continue
        if last_seen is not None:
            previous_position, previous_cluster = last_seen
            if previous_cluster == frame.round_cluster:
                for missing in frames[previous_position + 1 : position]:
                    if missing.round_cluster is None:
                        missing.round_cluster = previous_cluster
        last_seen = (position, frame.round_cluster)


def add_confirmed_ocr_round_boundaries(
    frames: list[AnalyzedFrame],
    *,
    confirmation_readings: int = 2,
    maximum_confirmation_span_seconds: float = 20.0,
    maximum_signature_replacement_lag_seconds: float = 45.0,
) -> list[dict[str, Any]]:
    """Add boundaries when the directly read round label changes.

    The signature detector remains responsible for honba-only changes.  OCR
    may add a missed base-round boundary, but it never removes an existing
    signature boundary.  Two matching resolved readings are required so one
    OCR substitution cannot split a round.
    """

    if confirmation_readings < 1:
        raise ValueError("confirmation_readings must be positive")
    if maximum_confirmation_span_seconds <= 0:
        raise ValueError("maximum_confirmation_span_seconds must be positive")
    existing_boundaries: set[int] = set()
    previous_cluster: int | None = None
    for position, frame in enumerate(frames):
        if frame.round_cluster is None:
            continue
        if frame.round_cluster != previous_cluster:
            existing_boundaries.add(position)
            previous_cluster = frame.round_cluster

    ocr_boundaries: list[dict[str, Any]] = []
    confirmed_label: str | None = None
    pending_label: str | None = None
    pending_positions: list[int] = []
    for position, frame in enumerate(frames):
        label = frame.round_label
        if label is None:
            continue
        if confirmed_label is not None and label == confirmed_label:
            pending_label = None
            pending_positions.clear()
            continue
        pending_expired = (
            pending_positions
            and frame.timestamp_seconds
            - frames[pending_positions[0]].timestamp_seconds
            > maximum_confirmation_span_seconds
        )
        if label != pending_label or pending_expired:
            pending_label = label
            pending_positions = [position]
        else:
            pending_positions.append(position)
        if len(pending_positions) < confirmation_readings:
            continue
        if confirmed_label is None:
            confirmed_label = pending_label
            pending_label = None
            pending_positions.clear()
            continue
        boundary_position = pending_positions[0]
        replaced_signature_boundary: int | None = None
        later_signature_boundaries = sorted(
            value for value in existing_boundaries if value > boundary_position
        )
        if later_signature_boundaries:
            next_boundary = later_signature_boundaries[0]
            lag = (
                frames[next_boundary].timestamp_seconds
                - frames[boundary_position].timestamp_seconds
            )
            next_label = frames[next_boundary].round_label
            if (
                lag <= maximum_signature_replacement_lag_seconds
                and next_label == pending_label
            ):
                # The signature transition is the delayed observation of the
                # same base-round change already confirmed by OCR.  Move it
                # earlier instead of creating a second (false honba) split.
                existing_boundaries.remove(next_boundary)
                replaced_signature_boundary = next_boundary
        existing_boundaries.add(boundary_position)
        ocr_boundaries.append(
            {
                "position": boundary_position,
                "timestampSeconds": round(
                    frames[boundary_position].timestamp_seconds, 6
                ),
                "previousRoundLabel": confirmed_label,
                "roundLabel": pending_label,
                "confirmationReadings": len(pending_positions),
                "replacedSignatureBoundaryPosition": replaced_signature_boundary,
            }
        )
        confirmed_label = pending_label
        pending_label = None
        pending_positions.clear()

    cluster = 0
    for position, frame in enumerate(frames):
        if position in existing_boundaries:
            cluster += 1
        # Once a round has begun, cutaways and the signature detector's
        # unassigned debounce frames still belong to that round.  Keeping
        # ``None`` here delayed an OCR-confirmed boundary until the next
        # signature cluster appeared.
        frame.round_cluster = cluster or None
    return ocr_boundaries


def build_intervals(frames: list[AnalyzedFrame]) -> list[dict[str, Any]]:
    if not frames:
        return []
    intervals: list[dict[str, Any]] = []
    start = frames[0]
    previous = frames[0]
    for frame in frames[1:]:
        same = (
            frame.scene_class == previous.scene_class
            and frame.round_cluster == previous.round_cluster
        )
        if not same:
            intervals.append(
                {
                    "startSeconds": round(start.timestamp_seconds, 6),
                    "endSeconds": round(frame.timestamp_seconds, 6),
                    "sceneClass": start.scene_class,
                    "roundCluster": start.round_cluster,
                    "sampleCount": previous.index - start.index + 1,
                }
            )
            start = frame
        previous = frame
    intervals.append(
        {
            "startSeconds": round(start.timestamp_seconds, 6),
            "endSeconds": round(previous.timestamp_seconds, 6),
            "sceneClass": start.scene_class,
            "roundCluster": start.round_cluster,
            "sampleCount": previous.index - start.index + 1,
        }
    )
    return intervals


def scan_video(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    width: int = 960,
    force: bool = False,
    player_panel_score_rois: tuple[NormalizedBox, ...] | None = None,
    player_panel_accent_rois: tuple[NormalizedBox, ...] | None = None,
    minimum_panel_presence_score: float = 0.80,
    minimum_player_panel_accent_fraction: float = 0.20,
    minimum_table_green_fraction: float = 0.18,
    minimum_panel_table_green_fraction: float = 0.08,
    minimum_table_green_grid_coverage: float = 0.50,
    enable_round_ocr: bool = True,
    round_ocr_batch_size: int = 16,
) -> Path:
    output_root = Path(output_dir)
    keyframe_dir = output_root / "keyframes"
    images, timestamps = extract_keyframes(
        video_path, keyframe_dir, width=width, force=force
    )
    frames = [
        analyze_frame(
            index,
            timestamp,
            image_path,
            player_panel_score_rois=player_panel_score_rois,
            player_panel_accent_rois=player_panel_accent_rois,
            minimum_panel_presence_score=minimum_panel_presence_score,
            minimum_player_panel_accent_fraction=(
                minimum_player_panel_accent_fraction
            ),
            minimum_table_green_fraction=minimum_table_green_fraction,
            minimum_panel_table_green_fraction=minimum_panel_table_green_fraction,
            minimum_table_green_grid_coverage=(
                minimum_table_green_grid_coverage
            ),
        )
        for index, (timestamp, image_path) in enumerate(
            zip(timestamps, images, strict=True), start=1
        )
    ]
    round_ocr_readings = []
    if enable_round_ocr:
        # Round-label OCR is gated by the round overlay itself, not by the
        # lower four-player panel.  Result/deal close-ups retain the official
        # round overlay while the lower panel may be absent or visually
        # different; requiring that panel delayed real boundaries.  Legal
        # label normalization plus two readings inside a bounded time window
        # provide the substitution guard instead.
        eligible_frames = [
            frame for frame in frames if frame.round_overlay_score >= 0.30
        ]
        if eligible_frames:
            round_ocr_readings = read_round_overlays(
                [frame.image_path for frame in eligible_frames],
                output_root / "round_ocr",
                batch_size=round_ocr_batch_size,
            )
            for frame, reading in zip(
                eligible_frames, round_ocr_readings, strict=True
            ):
                frame.round_label = reading.label
                frame.round_label_raw_text = reading.raw_text
                frame.round_label_evidence_image = reading.evidence_image
    assign_round_clusters(frames)
    ocr_boundaries = add_confirmed_ocr_round_boundaries(frames)
    intervals = build_intervals(frames)
    transitions = []
    expected_labels = [
        ("東1局", "1z1"),
        ("東2局", "1z2"),
        ("東3局", "1z3"),
        ("東4局", "1z4"),
        ("南1局", "2z1"),
        ("南2局", "2z2"),
        ("南3局", "2z3"),
        ("南4局", "2z4"),
        ("西1局", "3z1"),
        ("西2局", "3z2"),
        ("西3局", "3z3"),
        ("西4局", "3z4"),
    ]
    cluster_signatures: dict[int, np.ndarray] = {}
    cluster_labels: dict[int, str] = {}
    for cluster in sorted(
        {frame.round_cluster for frame in frames if frame.round_cluster is not None}
    ):
        signatures = [
            frame._round_signature
            for frame in frames
            if frame.round_cluster == cluster and frame._round_signature is not None
        ][:9]
        cluster_signatures[cluster] = np.mean(np.stack(signatures), axis=0) >= 0.5
        labels = [
            frame.round_label
            for frame in frames
            if frame.round_cluster == cluster and frame.round_label is not None
        ]
        if labels:
            cluster_labels[cluster] = Counter(labels).most_common(1)[0][0]

    previous_cluster: int | None = None
    expected_base_index = 0
    expected_honba = 0
    previous_round_label: str | None = None
    label_to_expected = {label: base for label, base in expected_labels}
    for frame in frames:
        if frame.round_cluster is not None and frame.round_cluster != previous_cluster:
            observed_round_label = cluster_labels.get(frame.round_cluster)
            if previous_cluster is not None:
                base_changed = (
                    observed_round_label != previous_round_label
                    if observed_round_label is not None
                    and previous_round_label is not None
                    else _distance(
                        cluster_signatures[previous_cluster],
                        cluster_signatures[frame.round_cluster],
                    )
                    > 0.17
                )
                if base_changed:
                    expected_base_index += 1
                    expected_honba = 0
                else:
                    expected_honba += 1
            expected = (
                (
                    observed_round_label,
                    label_to_expected.get(observed_round_label),
                )
                if observed_round_label is not None
                else expected_labels[expected_base_index]
                if expected_base_index < len(expected_labels)
                else (None, None)
            )
            transitions.append(
                {
                    "roundCluster": frame.round_cluster,
                    "candidateStartSeconds": round(frame.timestamp_seconds, 6),
                    "expectedRound": expected[0],
                    "expectedRoundBaseId": expected[1],
                    "expectedHonba": expected_honba,
                    "expectedRoundId": (
                        f"{expected[1]}-{expected_honba}" if expected[1] else None
                    ),
                    "status": "inferred",
                    "roundLabelSource": (
                        "ocr" if observed_round_label is not None else "legal_progression"
                    ),
                    "honbaSource": (
                        "honba_signature"
                        if frame._honba_signature is not None
                        else "legal_progression"
                    ),
                    "reason": (
                        "round label read directly by OCR; honba assigned from "
                        "confirmed signature transition"
                        if observed_round_label is not None
                        else "round name and honba counter signatures changed consistently; "
                        "identity assigned from legal round progression"
                    ),
                }
            )
            previous_cluster = frame.round_cluster
            previous_round_label = observed_round_label

    result_path = output_root / "scenes.json"
    payload = {
        "schemaVersion": 1,
        "video": str(Path(video_path).resolve()),
        "sampling": {"method": "keyframes", "width": width},
        "roundOcr": {
            "enabled": enable_round_ocr,
            "readingCount": len(round_ocr_readings),
            "resolvedReadingCount": sum(
                value.label is not None for value in round_ocr_readings
            ),
            "addedBoundaries": ocr_boundaries,
            "method": "windows_ocr_isolated_round_overlay",
            "manualLabelsUsed": False,
        },
        "frameCount": len(frames),
        "sceneSummary": {
            scene: sum(frame.scene_class == scene for frame in frames)
            for scene in ("table", "cutaway", "non_match")
        },
        "roundTransitions": transitions,
        "intervals": intervals,
        "frames": [frame.to_dict(output_root) for frame in frames],
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": False,
    }
    write_json_atomic(result_path, payload)
    return result_path
