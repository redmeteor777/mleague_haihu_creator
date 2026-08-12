from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mleague_haihu_creator.scene_scan import (
    AnalyzedFrame,
    analyze_frame,
    add_confirmed_ocr_round_boundaries,
    assign_round_clusters,
    round_overlay_score,
    table_green_fraction,
    table_green_grid_coverage,
)
import mleague_haihu_creator.scene_scan as scene_scan_module


def _frame(
    index: int,
    signature: np.ndarray | None,
    honba: np.ndarray | None = None,
) -> AnalyzedFrame:
    return AnalyzedFrame(
        index=index,
        timestamp_seconds=float(index),
        image_path=Path(f"frame_{index}.jpg"),
        scene_class="table" if signature is not None else "non_match",
        round_overlay_score=1.0 if signature is not None else 0.0,
        table_green_fraction=0.5,
        _round_signature=signature,
        _honba_signature=honba,
    )


def test_round_overlay_border_score() -> None:
    image = Image.new("RGB", (1920, 1080), "black")
    draw = ImageDraw.Draw(image)
    draw.rectangle((65, 39, 240, 49), fill="white")
    draw.rectangle((65, 112, 240, 121), fill="white")
    draw.rectangle((50, 50, 64, 112), fill="white")
    draw.rectangle((240, 50, 254, 112), fill="white")
    assert round_overlay_score(np.asarray(image)) > 0.9


def test_table_green_fraction() -> None:
    felt = np.zeros((270, 480, 3), dtype=np.uint8)
    felt[:, :] = [45, 130, 105]
    neutral = np.zeros((270, 480, 3), dtype=np.uint8)
    neutral[:, :] = [90, 90, 90]
    assert table_green_fraction(felt) > 0.95
    assert table_green_fraction(neutral) == 0.0
    assert table_green_grid_coverage(felt) == 1.0
    assert table_green_grid_coverage(neutral) == 0.0


def test_table_green_grid_coverage_rejects_concentrated_green() -> None:
    image = np.zeros((270, 480, 3), dtype=np.uint8)
    image[140:260, 160:320] = [45, 130, 105]

    assert table_green_fraction(image) > 0.08
    assert table_green_grid_coverage(image) < 0.50


def test_lower_player_panels_allow_lower_green_table_closeup(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (480, 270), "black").save(path)
    monkeypatch.setattr(scene_scan_module, "round_overlay_score", lambda _rgb: 0.5)
    monkeypatch.setattr(scene_scan_module, "table_green_fraction", lambda _rgb: 0.10)
    monkeypatch.setattr(
        scene_scan_module, "table_green_grid_coverage", lambda _rgb: 0.75
    )
    monkeypatch.setattr(
        scene_scan_module,
        "player_panel_presence_score",
        lambda _rgb, **_kwargs: 0.95,
    )

    frame = analyze_frame(
        1,
        1.0,
        path,
        player_panel_score_rois=(
            (0.0, 0.8, 0.2, 1.0),
            (0.2, 0.8, 0.4, 1.0),
            (0.4, 0.8, 0.6, 1.0),
            (0.6, 0.8, 0.8, 1.0),
        ),
    )

    assert frame.scene_class == "table"
    assert frame.lower_player_panel_score == 0.95


def test_round_signature_is_rejected_without_four_player_panel(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "pregame.jpg"
    Image.new("RGB", (480, 270), "black").save(path)
    monkeypatch.setattr(scene_scan_module, "round_overlay_score", lambda _rgb: 0.9)
    monkeypatch.setattr(scene_scan_module, "table_green_fraction", lambda _rgb: 0.0)
    monkeypatch.setattr(
        scene_scan_module,
        "player_panel_presence_score",
        lambda _rgb, **_kwargs: 0.4,
    )

    frame = analyze_frame(
        1,
        0.0,
        path,
        player_panel_score_rois=(
            (0.0, 0.8, 0.2, 1.0),
            (0.2, 0.8, 0.4, 1.0),
            (0.4, 0.8, 0.6, 1.0),
            (0.6, 0.8, 0.8, 1.0),
        ),
    )

    assert frame.scene_class == "cutaway"
    assert frame._round_signature is None
    assert frame._honba_signature is None


def test_round_cluster_change_requires_consensus() -> None:
    first = np.zeros(100, dtype=bool)
    second = first.copy()
    second[:20] = True
    noise = first.copy()
    noise[:5] = True
    frames = [
        _frame(1, first),
        _frame(2, first),
        _frame(3, noise),
        _frame(4, first),
        _frame(5, second),
        _frame(6, second),
        _frame(7, second),
    ]
    assign_round_clusters(
        frames,
        change_threshold=0.50,
        confirmation_frames=3,
        consistency_threshold=0.01,
    )
    assert [frame.round_cluster for frame in frames] == [1, 1, 1, 1, 2, 2, 2]


def test_honba_change_creates_round_cluster() -> None:
    round_value = np.zeros(100, dtype=bool)
    zero_honba = np.zeros(100, dtype=bool)
    one_honba = np.ones(100, dtype=bool)
    frames = [
        _frame(1, round_value, zero_honba),
        _frame(2, round_value, zero_honba),
        _frame(3, round_value, one_honba),
        _frame(4, round_value, one_honba),
        _frame(5, round_value, one_honba),
    ]

    assign_round_clusters(frames, confirmation_frames=3)

    assert [frame.round_cluster for frame in frames] == [1, 1, 2, 2, 2]


def test_direct_ocr_adds_a_missed_base_round_boundary() -> None:
    signature = np.zeros(100, dtype=bool)
    frames = [_frame(index, signature) for index in range(1, 7)]
    for frame in frames:
        frame.round_cluster = 1
    for frame, label in zip(
        frames,
        ["東2局", "東2局", None, "東3局", "東3局", "東3局"],
        strict=True,
    ):
        frame.round_label = label

    added = add_confirmed_ocr_round_boundaries(frames)

    assert [frame.round_cluster for frame in frames] == [1, 1, 1, 2, 2, 2]
    assert added[0]["previousRoundLabel"] == "東2局"
    assert added[0]["roundLabel"] == "東3局"


def test_ocr_boundary_assigns_signature_debounce_frames_to_new_round() -> None:
    signature = np.zeros(100, dtype=bool)
    frames = [_frame(index, signature) for index in range(1, 8)]
    for index, frame in enumerate(frames):
        frame.round_cluster = 1 if index < 2 else 2 if index >= 5 else None
    for frame, label in zip(
        frames,
        ["東1局", "東1局", "東2局", "東2局", "東2局", "東2局", "東2局"],
        strict=True,
    ):
        frame.round_label = label

    added = add_confirmed_ocr_round_boundaries(frames)

    assert added[0]["timestampSeconds"] == 3.0
    assert added[0]["replacedSignatureBoundaryPosition"] == 5
    assert [frame.round_cluster for frame in frames] == [1, 1, 2, 2, 2, 2, 2]


def test_single_ocr_substitution_does_not_split_round() -> None:
    signature = np.zeros(100, dtype=bool)
    frames = [_frame(index, signature) for index in range(1, 6)]
    for frame in frames:
        frame.round_cluster = 1
    for frame, label in zip(
        frames,
        ["東2局", "東2局", "東3局", "東2局", "東2局"],
        strict=True,
    ):
        frame.round_label = label

    added = add_confirmed_ocr_round_boundaries(frames)

    assert [frame.round_cluster for frame in frames] == [1, 1, 1, 1, 1]
    assert added == []


def test_initial_ocr_label_requires_confirmation() -> None:
    signature = np.zeros(100, dtype=bool)
    frames = [_frame(index, signature) for index in range(1, 6)]
    for frame in frames:
        frame.round_cluster = 1
    for frame, label in zip(
        frames,
        ["南4局", "東2局", "東2局", "東3局", "東3局"],
        strict=True,
    ):
        frame.round_label = label

    added = add_confirmed_ocr_round_boundaries(frames)

    assert [frame.round_cluster for frame in frames] == [1, 1, 1, 2, 2]
    assert added[0]["previousRoundLabel"] == "東2局"


def test_ocr_confirmation_expires_across_a_long_gap() -> None:
    signature = np.zeros(100, dtype=bool)
    frames = [_frame(index, signature) for index in (1, 2, 3, 30, 31)]
    for frame in frames:
        frame.round_cluster = 1
    for frame, label in zip(
        frames,
        ["東2局", "東2局", "東3局", "東3局", "東2局"],
        strict=True,
    ):
        frame.round_label = label

    added = add_confirmed_ocr_round_boundaries(
        frames, maximum_confirmation_span_seconds=20.0
    )

    assert [frame.round_cluster for frame in frames] == [1, 1, 1, 1, 1]
    assert added == []
