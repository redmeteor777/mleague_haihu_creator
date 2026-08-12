import numpy as np

from mleague_haihu_creator.hand_vision import detect_hand_row


def test_detect_hand_row_finds_wide_light_component() -> None:
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    image[250:330, 220:720] = 220

    result = detect_hand_row(image)

    assert result is not None
    assert result.box == (220, 250, 720, 330)


def test_detect_hand_row_ignores_small_component() -> None:
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    image[250:270, 220:260] = 220

    assert detect_hand_row(image) is None
