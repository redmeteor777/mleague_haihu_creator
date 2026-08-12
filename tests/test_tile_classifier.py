from mleague_haihu_creator.tile_classifier import template_file_codes


def test_template_file_codes_has_37_raw_tile_codes() -> None:
    values = template_file_codes()

    assert len(values) == 37
    assert set(values.values()) == {
        *range(11, 20),
        *range(21, 30),
        *range(31, 40),
        *range(41, 48),
        51,
        52,
        53,
    }
