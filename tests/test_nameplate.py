from __future__ import annotations

import numpy as np

from mleague_haihu_creator.nameplate import detect_nameplate_color_candidates


def test_detects_blue_plate_in_lower_middle_region() -> None:
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    image[250:310, 610:830] = (20, 70, 220)
    candidates = detect_nameplate_color_candidates(image)
    assert candidates[0].color == "blue"
    assert candidates[0].box == (610, 250, 830, 310)


def test_ignores_magenta_replay_border_in_lower_right_corner() -> None:
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    image[310:380, 780:950] = (220, 20, 120)
    assert detect_nameplate_color_candidates(image) == []
