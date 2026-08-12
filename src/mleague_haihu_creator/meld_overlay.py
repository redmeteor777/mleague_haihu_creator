from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image

from .nameplate import NameplateColorCandidate, detect_nameplate_color_candidates


@dataclass(frozen=True)
class MeldInsetProfile:
    """2025-26 geometry of the red-bordered lower-right meld inset."""

    profile_id: str = "m_league_2025_26"
    left: float = 0.821
    top: float = 0.567
    right: float = 0.992
    bottom: float = 0.785
    border_thickness: float = 0.008
    minimum_red_fraction: float = 0.45

    def __post_init__(self) -> None:
        if self.profile_id != "m_league_2025_26":
            raise ValueError("unsupported meld inset profile")
        if not 0 <= self.left < self.right <= 1 or not 0 <= self.top < self.bottom <= 1:
            raise ValueError("invalid normalized inset bounds")


@dataclass(frozen=True)
class MeldInsetObservation:
    frame_index: int
    timestamp_seconds: float
    image_path: str
    border_score: float
    inset_box: tuple[int, int, int, int]
    content_box: tuple[int, int, int, int]
    content_white_fraction: float | None = None
    content_fingerprint: str | None = None
    nameplate_candidates: tuple[NameplateColorCandidate, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value = {
            "frameIndex": self.frame_index,
            "timestampSeconds": round(self.timestamp_seconds, 6),
            "image": self.image_path,
            "borderScore": round(self.border_score, 6),
            "insetBox": list(self.inset_box),
            "contentBox": list(self.content_box),
        }
        if self.content_white_fraction is not None:
            value["contentWhiteFraction"] = round(self.content_white_fraction, 6)
        if self.content_fingerprint is not None:
            value["contentFingerprint"] = self.content_fingerprint
        value["nameplateColorCandidates"] = [
            candidate.to_dict() for candidate in self.nameplate_candidates
        ]
        return value


def meld_inset_content_descriptor(
    rgb: np.ndarray,
    content_box: tuple[int, int, int, int],
) -> tuple[float, str]:
    """Return a coarse inventory-area measure and deterministic visual hash."""
    x0, y0, x1, y1 = content_box
    content = rgb[y0:y1, x0:x1]
    if content.size == 0:
        raise ValueError("meld inset content box is empty")
    minimum = np.min(content, axis=2)
    maximum = np.max(content, axis=2)
    white = (minimum >= 145) & ((maximum - minimum) <= 80)
    white_fraction = float(np.mean(white))
    # Average hash is intentionally coarse: it groups repeated renderings for
    # later comparison but is never itself promoted to a meld event.
    gray = np.asarray(
        Image.fromarray(content).convert("L").resize((16, 16), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    bits = gray >= np.mean(gray)
    fingerprint = "".join(
        f"{int(''.join('1' if bit else '0' for bit in bits.ravel()[offset:offset + 4]), 2):x}"
        for offset in range(0, bits.size, 4)
    )
    return white_fraction, fingerprint


def _bounds(
    rgb: np.ndarray, profile: MeldInsetProfile
) -> tuple[int, int, int, int, int]:
    height, width = rgb.shape[:2]
    x0 = round(profile.left * width)
    y0 = round(profile.top * height)
    x1 = round(profile.right * width)
    y1 = round(profile.bottom * height)
    thickness = max(1, round(profile.border_thickness * min(width, height)))
    return x0, y0, x1, y1, thickness


def meld_inset_border_score(
    rgb: np.ndarray,
    *,
    profile: MeldInsetProfile = MeldInsetProfile(),
) -> float:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape HxWx3")
    x0, y0, x1, y1, thickness = _bounds(rgb, profile)
    red = rgb[:, :, 0].astype(np.int16)
    green = rgb[:, :, 1].astype(np.int16)
    blue = rgb[:, :, 2].astype(np.int16)
    red_mask = (red >= 70) & (red >= green + 25) & (red >= blue + 25)
    borders = (
        red_mask[y0 : y0 + thickness, x0:x1],
        red_mask[y1 - thickness : y1, x0:x1],
        red_mask[y0:y1, x0 : x0 + thickness],
        red_mask[y0:y1, x1 - thickness : x1],
    )
    return float(np.mean([np.mean(value) for value in borders]))


def detect_meld_inset(
    rgb: np.ndarray,
    *,
    profile: MeldInsetProfile = MeldInsetProfile(),
) -> tuple[float, tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    score = meld_inset_border_score(rgb, profile=profile)
    if score < profile.minimum_red_fraction:
        return None
    x0, y0, x1, y1, thickness = _bounds(rgb, profile)
    return (
        score,
        (x0, y0, x1, y1),
        (x0 + thickness, y0 + thickness, x1 - thickness, y1 - thickness),
    )


def scan_meld_inset_directory(
    frame_paths: Iterable[str | Path],
    *,
    start_seconds: float,
    fps: float,
    profile: MeldInsetProfile = MeldInsetProfile(),
) -> dict[str, Any]:
    if fps <= 0:
        raise ValueError("fps must be positive")
    observations = []
    paths = tuple(Path(value) for value in frame_paths)
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        detected = detect_meld_inset(rgb, profile=profile)
        if detected is None:
            continue
        score, inset_box, content_box = detected
        white_fraction, fingerprint = meld_inset_content_descriptor(rgb, content_box)
        observations.append(
            MeldInsetObservation(
                frame_index=index,
                timestamp_seconds=start_seconds + index / fps,
                image_path=path.as_posix(),
                border_score=score,
                inset_box=inset_box,
                content_box=content_box,
                content_white_fraction=white_fraction,
                content_fingerprint=fingerprint,
                nameplate_candidates=tuple(
                    detect_nameplate_color_candidates(rgb)[:3]
                ),
            )
        )
    episodes = cluster_meld_inset_observations(observations)
    content_states = cluster_meld_inset_content_states(episodes)
    return {
        "schemaVersion": 1,
        "artifactType": "meld_inset_observations",
        "profileId": profile.profile_id,
        "sampling": {
            "startSeconds": start_seconds,
            "fps": fps,
            "frameCount": len(paths),
        },
        "observations": [value.to_dict() for value in observations],
        "episodes": episodes,
        "contentStates": content_states,
        "events": [
            {
                "eventRef": episode["episodeRef"],
                "sourceFrames": list(episode["sourceImages"]),
                "nameplateColors": list(episode["nameplateColors"]),
                "nameplateCrops": list(episode["nameplateCrops"]),
            }
            for episode in episodes
        ],
        "summary": {
            "observationCount": len(observations),
            "episodeCount": len(episodes),
            "uniqueContentStateCount": len(content_states),
            "candidateMeldTransitionCount": len(content_states),
        },
        "manualLabelsUsed": False,
        "limitations": [
            "inset detection does not itself classify meld kind or tile",
            "profile is valid only for the 2025-26 broadcast overlay",
        ],
    }


def _fingerprint_distance(left: str, right: str) -> int:
    if len(left) != len(right):
        raise ValueError("meld content fingerprints must have equal length")
    return (int(left, 16) ^ int(right, 16)).bit_count()


def cluster_meld_inset_content_states(
    episodes: Iterable[Mapping[str, Any]],
    *,
    maximum_hamming_distance: int = 8,
    maximum_white_fraction_delta: float = 0.02,
) -> list[dict[str, Any]]:
    """Group camera episodes that render the same persistent meld inventory."""
    if maximum_hamming_distance < 0:
        raise ValueError("maximum_hamming_distance must be non-negative")
    if maximum_white_fraction_delta < 0:
        raise ValueError("maximum_white_fraction_delta must be non-negative")
    states: list[dict[str, Any]] = []
    for episode in sorted(episodes, key=lambda value: float(value["startSeconds"])):
        representative = episode.get("representative", {})
        fingerprint = representative.get("contentFingerprint")
        white_fraction = episode.get("contentWhiteFractionMedian")
        if fingerprint is None or white_fraction is None:
            continue
        matching = next(
            (
                state
                for state in states
                if _fingerprint_distance(str(fingerprint), state["representativeFingerprint"])
                <= maximum_hamming_distance
                and abs(float(white_fraction) - state["contentWhiteFractionMedian"])
                <= maximum_white_fraction_delta
            ),
            None,
        )
        if matching is None:
            states.append(
                {
                    "contentStateRef": f"meld-content-state-{len(states) + 1:04d}",
                    "firstSeenAt": float(episode["startSeconds"]),
                    "lastSeenAt": float(episode["endSeconds"]),
                    "episodeRefs": [str(episode["episodeRef"])],
                    "representativeFingerprint": str(fingerprint),
                    "representativeImage": representative.get("image"),
                    "representativeContentBox": representative.get("contentBox"),
                    "contentWhiteFractions": [float(white_fraction)],
                    "contentWhiteFractionMedian": float(white_fraction),
                }
            )
            continue
        matching["lastSeenAt"] = float(episode["endSeconds"])
        matching["episodeRefs"].append(str(episode["episodeRef"]))
        matching["contentWhiteFractions"].append(float(white_fraction))
        matching["contentWhiteFractionMedian"] = float(
            np.median(matching["contentWhiteFractions"])
        )
    return [
        {
            "contentStateRef": state["contentStateRef"],
            "firstSeenAt": round(state["firstSeenAt"], 6),
            "lastSeenAt": round(state["lastSeenAt"], 6),
            "episodeRefs": list(state["episodeRefs"]),
            "episodeCount": len(state["episodeRefs"]),
            "representativeFingerprint": state["representativeFingerprint"],
            "representativeImage": state["representativeImage"],
            "representativeContentBox": state["representativeContentBox"],
            "contentWhiteFractionMedian": round(
                state["contentWhiteFractionMedian"], 6
            ),
            "candidateFineScanWindow": {
                # The inset may not be shown until several turns after the
                # actual exposure.  Ten seconds missed a confirmed early pon
                # in the East-1 calibration sample, so retain a wider search
                # interval.  This is only a candidate window; it does not
                # assert that the call occurred at its beginning.
                "startSeconds": round(max(0.0, state["firstSeenAt"] - 20.0), 6),
                "endSeconds": round(state["firstSeenAt"] + 3.0, 6),
            },
            "needsTileClassification": True,
            "needsActorResolution": True,
            "status": "inventory_content_state",
        }
        for state in states
    ]


def cluster_meld_inset_observations(
    observations: Iterable[MeldInsetObservation],
    *,
    maximum_frame_gap: int = 1,
    minimum_observations: int = 2,
) -> list[dict[str, Any]]:
    """Cluster repeated inset frames into camera-shot inventory snapshots.

    An inset remains on screen for several frames and may reappear after a
    camera cut.  Episodes are observations to classify, not call events: the
    same already-open meld can occur in several episodes.
    """
    if maximum_frame_gap < 0:
        raise ValueError("maximum_frame_gap must be non-negative")
    if minimum_observations < 1:
        raise ValueError("minimum_observations must be positive")
    ordered = sorted(observations, key=lambda value: value.frame_index)
    groups: list[list[MeldInsetObservation]] = []
    for observation in ordered:
        if (
            not groups
            or observation.frame_index
            > groups[-1][-1].frame_index + maximum_frame_gap + 1
        ):
            groups.append([observation])
        else:
            groups[-1].append(observation)
    episodes = []
    for group in groups:
        if len(group) < minimum_observations:
            continue
        representative = max(group, key=lambda value: value.border_score)
        white_fractions = [
            value.content_white_fraction
            for value in group
            if value.content_white_fraction is not None
        ]
        nameplate_colors = sorted(
            {
                value.nameplate_candidates[0].color
                for value in group
                if value.nameplate_candidates
            }
        )
        nameplate_crops = [
            {
                "path": value.image_path,
                "box": list(value.nameplate_candidates[0].box),
            }
            for value in group
            if value.nameplate_candidates
        ]
        episodes.append(
            {
                "episodeRef": f"meld-inset-episode-{len(episodes) + 1:04d}",
                "firstFrameIndex": group[0].frame_index,
                "lastFrameIndex": group[-1].frame_index,
                "startSeconds": round(group[0].timestamp_seconds, 6),
                "endSeconds": round(group[-1].timestamp_seconds, 6),
                "observationCount": len(group),
                "representative": representative.to_dict(),
                "contentWhiteFractionMedian": (
                    round(float(np.median(white_fractions)), 6)
                    if white_fractions
                    else None
                ),
                "sourceImages": [value.image_path for value in group],
                "nameplateColors": nameplate_colors,
                "nameplateCrops": nameplate_crops,
                "status": "inventory_snapshot_candidate",
            }
        )
    return episodes


def nearest_preceding_meld_inset(
    artifact: dict[str, Any],
    *,
    trigger_seconds: float,
    maximum_lookback_seconds: float = 20.0,
) -> dict[str, Any] | None:
    if maximum_lookback_seconds < 0:
        raise ValueError("maximum lookback must be non-negative")
    candidates = [
        value
        for value in artifact.get("observations", [])
        if trigger_seconds - maximum_lookback_seconds
        <= float(value["timestampSeconds"])
        <= trigger_seconds
    ]
    return max(
        candidates,
        key=lambda value: (
            float(value["timestampSeconds"]),
            float(value.get("borderScore", 0.0)),
        ),
        default=None,
    )
