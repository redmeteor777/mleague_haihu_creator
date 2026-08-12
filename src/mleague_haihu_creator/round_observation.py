from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image

from .hand_vision import HandRowCandidate, detect_hand_row
from .nameplate import NameplateColorCandidate, detect_nameplate_color_candidates
from .review import ReviewImage, ReviewItem


@dataclass(frozen=True)
class HandFrameObservation:
    frame_index: int
    timestamp_seconds: float
    image_path: Path
    hand: HandRowCandidate
    sharpness: float
    visual_signature: np.ndarray
    nameplate_candidates: tuple[NameplateColorCandidate, ...] = ()
    hand_signature: np.ndarray | None = None

    @property
    def quality(self) -> float:
        return self.hand.score * (1.0 + min(self.sharpness, 1000.0) / 4000.0)


@dataclass(frozen=True)
class HandShot:
    shot_id: str
    start_seconds: float
    end_seconds: float
    frame_count: int
    representative: HandFrameObservation
    evidence: tuple[HandFrameObservation, ...]
    recognition_frames: tuple[HandFrameObservation, ...] = ()
    nameplate_color: str | None = None
    nameplate_confidence: float = 0.0
    nameplate_supporting_frames: int = 0
    nameplate_status: str = "needs_review"

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    def to_dict(self, root: Path) -> dict[str, Any]:
        representative = self.representative
        return {
            "shotId": self.shot_id,
            "startSeconds": round(self.start_seconds, 6),
            "endSeconds": round(self.end_seconds, 6),
            "frameCount": self.frame_count,
            "representative": _frame_to_dict(representative, root),
            "evidence": [_frame_to_dict(value, root) for value in self.evidence],
            "recognitionFrames": [
                _frame_to_dict(value, root) for value in self.recognition_frames
            ],
            "subjectObservation": {
                "nameplateColor": self.nameplate_color,
                "status": self.nameplate_status,
                "confidence": round(self.nameplate_confidence, 4),
                "supportingFrames": self.nameplate_supporting_frames,
                "note": "nameplate color alone does not confirm player identity",
            },
            "verification": {
                "status": "needs_review",
                "reasonCode": "unclassified_hand_shot",
                "question": "この手牌カットの対象選手と、含まれるツモ・打牌・副露を確認してください",
                "checklist": [
                    "ネームプレートまたは下段表示から対象選手を確認する",
                    "カット前後の河と手牌枚数から行動種別を確認する",
                    "解説再表示や小窓であり新規イベントではない可能性を確認する",
                ],
            },
        }

    def to_review_item(self, root: Path) -> ReviewItem:
        representative = self.representative
        images = tuple(
            ReviewImage(
                image_id=f"{self.shot_id}-image-{index}",
                path=_relative(value.image_path, root),
                role="context" if value is representative else "crop",
                timestamp_seconds=value.timestamp_seconds,
                roi_pixels=value.hand.box,
            )
            for index, value in enumerate(self.evidence, start=1)
        )
        checklist = [
            "ネームプレートまたは下段表示から対象選手を確認する",
            "カット前後の河と手牌枚数から行動種別を確認する",
            "解説再表示や小窓であり新規イベントではない可能性を確認する",
        ]
        if self.duration_seconds >= 10.0:
            checklist.append("長いカット内に複数の行動が含まれていないか確認する")
        if self.frame_count == 1:
            checklist.append("単独検出なので誤検出または強い遮蔽でないか確認する")
        return ReviewItem(
            review_id=f"review-{self.shot_id}",
            target_ref=self.shot_id,
            reason_code="unclassified_hand_shot",
            question="この手牌カットの対象選手と行動を確認してください",
            checklist=tuple(checklist),
            candidates=(
                {"action": "draw_discard"},
                {"action": "call_discard"},
                {"action": "non_event_replay_or_overlay"},
            ),
            images=images,
        )


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _frame_to_dict(value: HandFrameObservation, root: Path) -> dict[str, Any]:
    return {
        "frameIndex": value.frame_index,
        "timestampSeconds": round(value.timestamp_seconds, 6),
        "image": _relative(value.image_path, root),
        "handBox": list(value.hand.box),
        "handScore": round(value.hand.score, 4),
        "sharpness": round(value.sharpness, 4),
        "quality": round(value.quality, 4),
        "nameplateColorCandidates": [
            candidate.to_dict() for candidate in value.nameplate_candidates
        ],
    }


def _signature(rgb: np.ndarray) -> np.ndarray:
    reduced = cv2.resize(rgb, (32, 18), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(reduced, cv2.COLOR_RGB2HSV)
    return hsv.astype(np.float32)


def visual_distance(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError("visual signatures must have the same shape")
    hue = np.abs(left[:, :, 0] - right[:, :, 0])
    hue = np.minimum(hue, 180.0 - hue) / 90.0
    saturation = np.abs(left[:, :, 1] - right[:, :, 1]) / 255.0
    value = np.abs(left[:, :, 2] - right[:, :, 2]) / 255.0
    return float(np.mean(0.25 * hue + 0.25 * saturation + 0.50 * value))


def _hand_signature(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = box
    crop = rgb[top:bottom, left:right]
    resized = cv2.resize(crop, (160, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 45, 120)
    return np.stack(
        [gray.astype(np.float32) / 255.0, edges.astype(np.float32) / 255.0],
        axis=2,
    )


def hand_visual_distance(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError("hand signatures must have the same shape")
    gray = np.mean(np.abs(left[:, :, 0] - right[:, :, 0]))
    edge = np.mean(np.abs(left[:, :, 1] - right[:, :, 1]))
    return float(0.35 * gray + 0.65 * edge)


def observe_hand_frame(
    image_path: Path,
    *,
    frame_index: int,
    timestamp_seconds: float,
    minimum_score: float = 120.0,
) -> HandFrameObservation | None:
    with Image.open(image_path) as source:
        rgb = np.asarray(source.convert("RGB"))
    hand = detect_hand_row(rgb)
    if hand is None or hand.score < minimum_score:
        return None
    left, top, right, bottom = hand.box
    gray = cv2.cvtColor(rgb[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return HandFrameObservation(
        frame_index=frame_index,
        timestamp_seconds=timestamp_seconds,
        image_path=image_path,
        hand=hand,
        sharpness=sharpness,
        visual_signature=_signature(rgb),
        nameplate_candidates=tuple(detect_nameplate_color_candidates(rgb)[:3]),
        hand_signature=_hand_signature(rgb, hand.box),
    )


def segment_hand_shots(
    observations: Iterable[HandFrameObservation],
    *,
    maximum_frame_gap: int = 2,
    cut_threshold: float = 0.18,
    evidence_limit: int = 3,
    recognition_frame_limit: int = 7,
    reliable_nameplate_confidence: float = 0.30,
    hand_change_threshold: float = 0.14,
) -> list[HandShot]:
    if maximum_frame_gap < 0:
        raise ValueError("maximum_frame_gap must be non-negative")
    if evidence_limit <= 0:
        raise ValueError("evidence_limit must be positive")
    if recognition_frame_limit <= 0:
        raise ValueError("recognition_frame_limit must be positive")
    if not 0.0 <= hand_change_threshold <= 1.0:
        raise ValueError("hand_change_threshold must be from 0 to 1")
    values = sorted(observations, key=lambda value: value.frame_index)

    def reliable_color(value: HandFrameObservation) -> str | None:
        if not value.nameplate_candidates:
            return None
        candidate = value.nameplate_candidates[0]
        if candidate.confidence < reliable_nameplate_confidence:
            return None
        return candidate.color

    groups: list[list[HandFrameObservation]] = []
    for value in values:
        if not groups:
            groups.append([value])
            continue
        previous = groups[-1][-1]
        gap = value.frame_index - previous.frame_index - 1
        is_cut = visual_distance(previous.visual_signature, value.visual_signature) > cut_threshold
        previous_color = reliable_color(previous)
        current_color = reliable_color(value)
        hand_changed = (
            previous_color is not None
            and previous_color == current_color
            and previous.hand_signature is not None
            and value.hand_signature is not None
            and hand_visual_distance(previous.hand_signature, value.hand_signature)
            > hand_change_threshold
        )
        color_changed = (
            previous_color is not None
            and current_color is not None
            and previous_color != current_color
        )
        if gap > maximum_frame_gap or is_cut or color_changed or hand_changed:
            groups.append([value])
        else:
            groups[-1].append(value)

    shots: list[HandShot] = []
    for index, group in enumerate(groups, start=1):
        ranked = sorted(group, key=lambda value: value.quality, reverse=True)
        evidence = tuple(sorted(ranked[:evidence_limit], key=lambda value: value.frame_index))
        recognition_frames = tuple(ranked[:recognition_frame_limit])
        color_weights: dict[str, float] = {}
        color_counts: dict[str, int] = {}
        for value in group:
            color = reliable_color(value)
            if color is None:
                continue
            confidence = value.nameplate_candidates[0].confidence
            color_weights[color] = color_weights.get(color, 0.0) + confidence
            color_counts[color] = color_counts.get(color, 0) + 1
        nameplate_color: str | None = None
        nameplate_confidence = 0.0
        nameplate_supporting_frames = 0
        nameplate_status = "needs_review"
        if color_weights:
            nameplate_color = max(color_weights, key=color_weights.get)
            total_weight = sum(color_weights.values())
            nameplate_confidence = color_weights[nameplate_color] / total_weight
            nameplate_supporting_frames = color_counts[nameplate_color]
            if nameplate_supporting_frames >= 2 and nameplate_confidence >= 0.80:
                nameplate_status = "confirmed"
        shots.append(
            HandShot(
                shot_id=f"hand-shot-{index:04d}",
                start_seconds=group[0].timestamp_seconds,
                end_seconds=group[-1].timestamp_seconds,
                frame_count=len(group),
                representative=ranked[0],
                evidence=evidence,
                recognition_frames=recognition_frames,
                nameplate_color=nameplate_color,
                nameplate_confidence=nameplate_confidence,
                nameplate_supporting_frames=nameplate_supporting_frames,
                nameplate_status=nameplate_status,
            )
        )
    return shots


def observe_frame_directory(
    frames: Iterable[Path],
    *,
    root: Path,
    start_seconds: float,
    fps: float,
    minimum_score: float = 120.0,
    maximum_frame_gap: int = 2,
    cut_threshold: float = 0.12,
    hand_change_threshold: float = 0.14,
) -> dict[str, Any]:
    if fps <= 0:
        raise ValueError("fps must be positive")
    paths = sorted(frames)
    observations = []
    for index, path in enumerate(paths):
        value = observe_hand_frame(
            path,
            frame_index=index,
            timestamp_seconds=start_seconds + index / fps,
            minimum_score=minimum_score,
        )
        if value is not None:
            observations.append(value)
    shots = segment_hand_shots(
        observations,
        maximum_frame_gap=maximum_frame_gap,
        cut_threshold=cut_threshold,
        hand_change_threshold=hand_change_threshold,
    )
    hand_distances = [
        hand_visual_distance(previous.hand_signature, current.hand_signature)
        for previous, current in zip(observations, observations[1:])
        if previous.hand_signature is not None
        and current.hand_signature is not None
        and current.frame_index - previous.frame_index - 1 <= maximum_frame_gap
    ]
    quantiles = {}
    if hand_distances:
        for quantile in (0.5, 0.75, 0.9, 0.95, 0.99):
            quantiles[str(quantile)] = round(float(np.quantile(hand_distances, quantile)), 6)
    return {
        "schemaVersion": 1,
        "artifactType": "round_hand_shot_index",
        "sampling": {
            "startSeconds": start_seconds,
            "fps": fps,
            "frameCount": len(paths),
            "minimumHandScore": minimum_score,
            "handChangeThreshold": hand_change_threshold,
            "handChangeDistanceQuantiles": quantiles,
        },
        "observationCount": len(observations),
        "shotCount": len(shots),
        "shots": [value.to_dict(root) for value in shots],
        "reviewQueue": [value.to_review_item(root).to_dict() for value in shots],
    }
