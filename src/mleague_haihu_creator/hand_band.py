from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import joblib
import numpy as np
from PIL import Image
from scipy import ndimage

from .hand_vision import detect_hand_row
from .season_profile import get_season_profile
from .tile_faces import (
    VALID_CONCEALED_TILE_COUNTS,
    detect_row_geometry,
    rectify_normalized_quadrilateral,
    rectify_hand_row,
)


COUNT_BANDS = ("count_13_14", "count_10_11", "count_7_8", "count_4_5")
REDUCED_BANDS = ("count_10_11", "count_7_8", "count_4_5")
QUALITY_CLASSES = ("valid_hand", "not_a_hand", "exclude")
LENGTH_CLASSES = ("count_13_14", "reduced_hand")
ALL_OUTPUT_CLASSES = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
    "not_a_hand",
    "exclude",
)
BAND_TO_COUNTS = {
    "count_13_14": (13, 14),
    "count_10_11": (10, 11),
    "count_7_8": (7, 8),
    "count_4_5": (4, 5),
    "count_1_2": (1, 2),
}

ROW_SIZE = (240, 80)
COLOUR_SIZE = (24, 8)
HOG_CONFIG = {
    "winSize": [240, 80],
    "blockSize": [32, 32],
    "blockStride": [16, 16],
    "cellSize": [16, 16],
    "nbins": 9,
}
QUALITY_FEATURE_ID = "broad_hand_row+opencv_hog_240x80+colour_24x8:v1"
LENGTH_FEATURE_ID = (
    "angle_profile_guarded_band_warp+face_component+rectified_hand_row+"
    "opencv_hog_240x80+colour_24x8+log_aspect:v5"
)
HIERARCHICAL_ARTIFACT_TYPE = "hierarchical_hand_band_classifier"
HIERARCHICAL_SCHEMA_VERSION = 3
MINIMUM_LENGTH_GEOMETRY_SCORE = 40.0
# Camera-angle A envelope drawn from the 2025-26 close-up composition.  The
# upper/lower edges follow the two table lines around the standing hand.  The
# left/right fractions correspond to the seams of the automatic-table lift
# opening and keep deposits/graphics outside the hand search band.  Angle B is
# excluded elsewhere.
ANGLE_A_HAND_SEARCH_ENVELOPE = (
    (0.00, 0.68),
    (1.00, 0.15),
    (1.00, 0.37),
    (0.00, 0.93),
)
ANGLE_A_HAND_SEARCH_GUARD_FRACTIONS = (0.10, 0.84)


def trim_quadrilateral_horizontally(
    quadrilateral: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    *,
    left_fraction: float,
    right_fraction: float,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """Trim a TL/TR/BR/BL quadrilateral along its perspective width."""
    if not 0.0 <= left_fraction < right_fraction <= 1.0:
        raise ValueError("guard fractions must satisfy 0 <= left < right <= 1")
    top_left, top_right, bottom_right, bottom_left = quadrilateral

    def interpolate(
        start: tuple[float, float], end: tuple[float, float], fraction: float
    ) -> tuple[float, float]:
        return (
            start[0] + (end[0] - start[0]) * fraction,
            start[1] + (end[1] - start[1]) * fraction,
        )

    return (
        interpolate(top_left, top_right, left_fraction),
        interpolate(top_left, top_right, right_fraction),
        interpolate(bottom_left, bottom_right, right_fraction),
        interpolate(bottom_left, bottom_right, left_fraction),
    )


ANGLE_A_HAND_SEARCH_POLYGON = trim_quadrilateral_horizontally(
    ANGLE_A_HAND_SEARCH_ENVELOPE,
    left_fraction=ANGLE_A_HAND_SEARCH_GUARD_FRACTIONS[0],
    right_fraction=ANGLE_A_HAND_SEARCH_GUARD_FRACTIONS[1],
)

_ANGLE_GEOMETRY_PROFILE = get_season_profile("2025-26").broadcast_vision.angle_geometry
ANGLE_B_HAND_SEARCH_POLYGON = trim_quadrilateral_horizontally(
    _ANGLE_GEOMETRY_PROFILE.angle_b_envelope,
    left_fraction=_ANGLE_GEOMETRY_PROFILE.angle_b_guard_fractions[0],
    right_fraction=_ANGLE_GEOMETRY_PROFILE.angle_b_guard_fractions[1],
)


def hand_search_polygon_for_angle(
    angle_class: str,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    if angle_class == "angle_a":
        return ANGLE_A_HAND_SEARCH_POLYGON
    if angle_class == "angle_b":
        return ANGLE_B_HAND_SEARCH_POLYGON
    raise ValueError(f"unsupported hand camera angle: {angle_class}")


@dataclass(frozen=True)
class HandBandModelInput:
    """The single preprocessing contract shared by training and inference."""

    quality_row_rgb: np.ndarray
    quality_feature: np.ndarray
    length_row_rgb: np.ndarray | None
    length_feature: np.ndarray | None
    length_geometry_score: float | None


def _hog_descriptor() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        _winSize=tuple(HOG_CONFIG["winSize"]),
        _blockSize=tuple(HOG_CONFIG["blockSize"]),
        _blockStride=tuple(HOG_CONFIG["blockStride"]),
        _cellSize=tuple(HOG_CONFIG["cellSize"]),
        _nbins=int(HOG_CONFIG["nbins"]),
    )


def row_image_feature(row_rgb: np.ndarray) -> np.ndarray:
    if row_rgb.ndim != 3 or row_rgb.shape[2] != 3 or row_rgb.size == 0:
        raise ValueError("row_rgb must be a non-empty RGB image")
    resized = cv2.resize(row_rgb, ROW_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    hog = _hog_descriptor().compute(gray).reshape(-1).astype(np.float32)
    colour = cv2.resize(
        resized, COLOUR_SIZE, interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0
    return np.concatenate((hog, colour.reshape(-1)))


def quality_row_rgb(rgb: np.ndarray) -> np.ndarray:
    candidate = detect_hand_row(rgb)
    if candidate is None:
        raise ValueError("no broad hand-row candidate found")
    left, top, right, bottom = candidate.box
    return rgb[top:bottom, left:right]


def _hand_face_box_in_rectified_band(
    band_rgb: np.ndarray,
) -> tuple[int, int, int, int] | None:
    """Locate a low-saturation standing-tile component inside the hand band."""
    hsv = cv2.cvtColor(band_rgb, cv2.COLOR_RGB2HSV)
    face = (hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 75)
    connected = cv2.morphologyEx(
        face.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((5, 13), dtype=np.uint8),
    ).astype(bool)
    labels, _ = ndimage.label(connected)
    best: tuple[float, tuple[int, int, int, int]] | None = None
    for label, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        width = x_slice.stop - x_slice.start
        height = y_slice.stop - y_slice.start
        if width < 35 or height < 25 or width / height < 0.75:
            continue
        original_fraction = float(np.mean(face[slices]))
        if original_fraction < 0.12:
            continue
        # The hand is a long, upright face component.  Width remains useful
        # only after the pink-band warp has removed the central table/river.
        score = width * np.sqrt(height) * original_fraction
        box = (x_slice.start, y_slice.start, x_slice.stop, y_slice.stop)
        if best is None or score > best[0]:
            best = (float(score), box)
    return None if best is None else best[1]


def _length_row_from_rectified_search_band(
    rgb: np.ndarray,
    search_polygon: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray | None, float | None]:
    band = rectify_normalized_quadrilateral(rgb, search_polygon)
    box = _hand_face_box_in_rectified_band(band)
    if box is None:
        return None, None
    left, top, right, bottom = box
    pad_x = round((right - left) * 0.10)
    pad_y = round((bottom - top) * 0.18)
    crop = band[
        max(0, top - pad_y) : min(band.shape[0], bottom + pad_y),
        max(0, left - pad_x) : min(band.shape[1], right + pad_x),
    ]
    geometry = detect_row_geometry(
        crop,
        expected_tile_counts=VALID_CONCEALED_TILE_COUNTS,
        line_slope_range=(-0.22, 0.22),
        line_intercept_range=(0.02, 0.98),
        top_intercept_range=(0.02, 0.62),
        bottom_intercept_range=(0.35, 0.98),
        separation_range=(0.18, 0.85),
        position_targets=(0.25, 0.72, 0.32),
    )
    if geometry is None:
        return None, None
    return rectify_hand_row(crop, geometry), float(geometry.score)


def length_row_rgb(
    rgb: np.ndarray,
    *,
    minimum_geometry_score: float = MINIMUM_LENGTH_GEOMETRY_SCORE,
    search_polygon: tuple[tuple[float, float], ...] | None = None,
    rectify_search_band: bool = False,
) -> tuple[np.ndarray | None, float | None]:
    detection_rgb = rgb
    geometry_options: dict[str, object] = {"search_polygon": search_polygon}
    if rectify_search_band:
        if search_polygon is None or len(search_polygon) != 4:
            raise ValueError(
                "rectify_search_band requires a four-point search_polygon"
            )
        return _length_row_from_rectified_search_band(rgb, search_polygon)
    geometry = detect_row_geometry(
        detection_rgb,
        expected_tile_counts=VALID_CONCEALED_TILE_COUNTS,
        **geometry_options,
    )
    if geometry is None or geometry.score < minimum_geometry_score:
        return None, None if geometry is None else float(geometry.score)
    return rectify_hand_row(detection_rgb, geometry), float(geometry.score)


def length_row_feature(row_rgb: np.ndarray) -> np.ndarray:
    base = row_image_feature(row_rgb)
    aspect = row_rgb.shape[1] / row_rgb.shape[0]
    return np.concatenate((base, np.asarray([np.log(max(aspect, 1e-6))], np.float32)))


def build_hand_band_model_input(
    rgb: np.ndarray,
    *,
    length_search_polygon: tuple[tuple[float, float], ...] | None = (
        ANGLE_A_HAND_SEARCH_POLYGON
    ),
    rectify_length_search_band: bool = True,
) -> HandBandModelInput:
    quality_row = quality_row_rgb(rgb)
    length_row, geometry_score = length_row_rgb(
        rgb,
        search_polygon=length_search_polygon,
        rectify_search_band=rectify_length_search_band,
    )
    return HandBandModelInput(
        quality_row_rgb=quality_row,
        quality_feature=row_image_feature(quality_row),
        length_row_rgb=length_row,
        length_feature=(length_row_feature(length_row) if length_row is not None else None),
        length_geometry_score=geometry_score,
    )


def build_hand_band_model_input_from_path(path: str | Path) -> HandBandModelInput:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    return build_hand_band_model_input(rgb)


def build_hand_band_model_input_for_angle(
    rgb: np.ndarray, *, angle_class: str
) -> HandBandModelInput:
    """Build the shared model input with the ROI profile selected by angle."""
    return build_hand_band_model_input(
        rgb,
        length_search_polygon=hand_search_polygon_for_angle(angle_class),
        rectify_length_search_band=True,
    )


def build_hand_band_model_input_from_path_for_angle(
    path: str | Path, *, angle_class: str
) -> HandBandModelInput:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    return build_hand_band_model_input_for_angle(rgb, angle_class=angle_class)


def _probabilities(model: Any, feature: np.ndarray) -> dict[str, float]:
    return {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_, model.predict_proba(feature.reshape(1, -1))[0]
        )
    }


def validate_hierarchical_artifact(artifact: Mapping[str, Any]) -> None:
    if artifact.get("artifactType") != HIERARCHICAL_ARTIFACT_TYPE:
        raise ValueError("unexpected hierarchical hand-band artifact type")
    if artifact.get("schemaVersion") != HIERARCHICAL_SCHEMA_VERSION:
        raise ValueError("unsupported hierarchical hand-band schema version")
    feature_contract = artifact.get("featureContract")
    if not isinstance(feature_contract, Mapping):
        raise ValueError("hierarchical hand-band artifact has no feature contract")
    if feature_contract.get("qualityFeatureId") != QUALITY_FEATURE_ID:
        raise ValueError("quality feature contract differs")
    if feature_contract.get("lengthFeatureId") != LENGTH_FEATURE_ID:
        raise ValueError("length feature contract differs")
    if tuple(artifact.get("qualityClasses", ())) != QUALITY_CLASSES:
        raise ValueError("quality class structure differs")
    if tuple(artifact.get("lengthClasses", ())) != LENGTH_CLASSES:
        raise ValueError("length class structure differs")
    if tuple(artifact.get("reducedClasses", ())) != REDUCED_BANDS:
        raise ValueError("reduced class structure differs")


def load_hierarchical_artifact(path: str | Path) -> dict[str, Any]:
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("model artifact must be a dictionary")
    validate_hierarchical_artifact(artifact)
    return artifact


def predict_hierarchy(
    artifact: Mapping[str, Any], model_input: HandBandModelInput
) -> dict[str, Any]:
    validate_hierarchical_artifact(artifact)
    quality = _probabilities(artifact["qualityModel"], model_input.quality_feature)
    quality_choice = max(quality, key=quality.__getitem__)
    selected = [quality[quality_choice]]
    stages: dict[str, Any] = {
        "quality": {"predictedClass": quality_choice, "probabilities": quality}
    }
    if quality_choice in ("not_a_hand", "exclude"):
        predicted_band = quality_choice
        status = "predicted"
    elif model_input.length_feature is None:
        return {
            "status": "needs_review",
            "predictedBand": None,
            "pathConfidence": None,
            "selectedStageProbabilities": selected,
            "stages": stages,
            "reason": "length_row_not_found",
        }
    else:
        length = _probabilities(artifact["lengthModel"], model_input.length_feature)
        length_choice = max(length, key=length.__getitem__)
        selected.append(length[length_choice])
        stages["length"] = {"predictedClass": length_choice, "probabilities": length}
        if length_choice == "count_13_14":
            predicted_band = "count_13_14"
        else:
            reduced = _probabilities(
                artifact["reducedModel"], model_input.length_feature
            )
            reduced_choice = max(reduced, key=reduced.__getitem__)
            selected.append(reduced[reduced_choice])
            stages["reduced"] = {
                "predictedClass": reduced_choice,
                "probabilities": reduced,
            }
            predicted_band = reduced_choice
        status = "predicted"
    return {
        "status": status,
        "predictedBand": predicted_band,
        "pathConfidence": min(selected),
        "selectedStageProbabilities": selected,
        "stages": stages,
        "reason": None,
    }


def expected_counts_from_prediction(prediction: Mapping[str, Any]) -> tuple[int, ...] | None:
    band = prediction.get("predictedBand")
    return BAND_TO_COUNTS.get(str(band))
