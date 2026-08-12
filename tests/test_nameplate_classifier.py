from __future__ import annotations

import cv2
import numpy as np
import pytest

from mleague_haihu_creator.nameplate_classifier import (
    NameplateMatch,
    aggregate_nameplate_matches,
    classify_nameplate_patch,
    descriptor_distance,
    extract_nameplate_patch,
    nameplate_descriptor,
)


def _plate(color: tuple[int, int, int], glyph_x: int) -> np.ndarray:
    image = np.full((80, 240, 3), color, dtype=np.uint8)
    cv2.rectangle(image, (glyph_x, 15), (glyph_x + 18, 65), (245, 245, 245), -1)
    cv2.line(image, (glyph_x + 35, 20), (glyph_x + 70, 60), (20, 20, 20), 5)
    return image


def test_extract_nameplate_patch_uses_normalized_layout_box() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    patch = extract_nameplate_patch(
        image, normalized_box=(0.5, 0.4, 0.9, 0.7)
    )
    assert patch.shape == (30, 80, 3)


def test_descriptor_distance_is_zero_for_same_patch() -> None:
    descriptor = nameplate_descriptor(_plate((20, 80, 200), 20))
    assert descriptor_distance(descriptor, descriptor) == 0.0


def test_four_class_match_uses_color_and_glyph_layout() -> None:
    patches = {
        "P0": _plate((20, 80, 200), 15),
        "P1": _plate((30, 150, 60), 45),
        "P2": _plate((180, 50, 80), 80),
        "P3": _plate((180, 150, 30), 120),
    }
    prototypes = {
        label: (nameplate_descriptor(patch),) for label, patch in patches.items()
    }
    query = patches["P2"].copy()
    query[:, :5] = 0
    matches = classify_nameplate_patch(query, prototypes)
    assert matches[0].label == "P2"
    assert matches[0].confidence > 0


def test_empty_patch_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        nameplate_descriptor(np.zeros((0, 0, 3), dtype=np.uint8))


def test_multiple_frame_vote_accepts_two_of_three_with_margin() -> None:
    result = aggregate_nameplate_matches(
        [
            [NameplateMatch("P2", 0.1, 0.4)],
            [NameplateMatch("P2", 0.12, 0.3)],
            [NameplateMatch("P0", 0.2, 0.1)],
        ]
    )
    assert result.label == "P2"
    assert result.agreement == pytest.approx(2 / 3)
    assert result.status == "inferred"


def test_unanimous_but_low_margin_vote_requires_review() -> None:
    result = aggregate_nameplate_matches(
        [
            [NameplateMatch("P1", 0.1, 0.01)],
            [NameplateMatch("P1", 0.1, 0.02)],
        ]
    )
    assert result.status == "needs_review"
