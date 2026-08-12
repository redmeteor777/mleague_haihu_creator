import cv2
import numpy as np

from mleague_haihu_creator.player_panel import (
    extract_normalized_patch,
    player_panel_presence_score,
    rank_rail_seats,
    seat_colour_prototypes,
    team_colour_descriptor,
)


ACCENT_ROIS = (
    (0.00, 0.80, 0.20, 1.00),
    (0.20, 0.80, 0.40, 1.00),
    (0.40, 0.80, 0.60, 1.00),
    (0.60, 0.80, 0.80, 1.00),
)


def test_lower_panels_define_ordered_seat_colour_prototypes() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    colours = (
        (20, 150, 80),
        (30, 80, 210),
        (130, 65, 35),
        (230, 150, 20),
    )
    for box, colour in zip(ACCENT_ROIS, colours, strict=True):
        left, top, right, bottom = box
        frame[
            round(top * 100) : round(bottom * 100),
            round(left * 100) : round(right * 100),
        ] = colour

    prototypes = seat_colour_prototypes(
        [frame, frame],
        accent_rois=ACCENT_ROIS,
    )
    for seat, box in enumerate(ACCENT_ROIS):
        descriptor = team_colour_descriptor(
            extract_normalized_patch(frame, box)
        )
        assert rank_rail_seats(descriptor, prototypes)[0].seat == seat


def test_player_panel_presence_requires_all_four_score_regions() -> None:
    frame = np.full((100, 100, 3), 30, dtype=np.uint8)
    score_rois = ACCENT_ROIS
    for box in score_rois:
        left, top, right, bottom = box
        x0, x1 = round(left * 100), round(right * 100)
        y0, y1 = round(top * 100), round(bottom * 100)
        for x in range(x0 + 2, x1 - 1, 4):
            cv2.line(frame, (x, y0 + 2), (x, y1 - 2), (255, 255, 255), 1)

    assert player_panel_presence_score(frame, score_rois=score_rois) >= 0.8

    frame[80:100, 60:80] = 120
    assert player_panel_presence_score(frame, score_rois=score_rois) < 0.8


def test_player_panel_presence_requires_all_four_accent_regions() -> None:
    frame = np.full((100, 100, 3), 30, dtype=np.uint8)
    score_rois = (
        (0.00, 0.60, 0.20, 0.80),
        (0.20, 0.60, 0.40, 0.80),
        (0.40, 0.60, 0.60, 0.80),
        (0.60, 0.60, 0.80, 0.80),
    )
    for box in score_rois:
        left, top, right, bottom = box
        x0, x1 = round(left * 100), round(right * 100)
        y0, y1 = round(top * 100), round(bottom * 100)
        for x in range(x0 + 2, x1 - 1, 4):
            cv2.line(frame, (x, y0 + 2), (x, y1 - 2), (255, 255, 255), 1)
    colours = ((20, 150, 80), (30, 80, 210), (130, 65, 35), (230, 150, 20))
    for box, colour in zip(ACCENT_ROIS, colours, strict=True):
        left, top, right, bottom = box
        frame[
            round(top * 100) : round(bottom * 100),
            round(left * 100) : round(right * 100),
        ] = colour

    assert (
        player_panel_presence_score(
            frame,
            score_rois=score_rois,
            accent_rois=ACCENT_ROIS,
        )
        >= 0.8
    )

    # A single-player statistics graphic can contain four score-like regions,
    # but it does not contain all four ordered team-colour accents.
    frame[80:100, 20:40] = 30
    assert (
        player_panel_presence_score(
            frame,
            score_rois=score_rois,
            accent_rois=ACCENT_ROIS,
        )
        < 0.8
    )
