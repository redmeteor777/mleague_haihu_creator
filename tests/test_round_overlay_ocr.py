from pathlib import Path

from PIL import Image

from mleague_haihu_creator.round_overlay_ocr import (
    build_round_overlay_ocr_sheet,
    normalize_round_label,
    read_round_overlay_batch,
)


def test_normalizes_round_label_variants() -> None:
    assert normalize_round_label("東 ２ 局") == "東2局"
    assert normalize_round_label("南三局") == "南3局"
    assert normalize_round_label("unreadable") is None


def test_builds_isolated_round_overlay_rows(tmp_path: Path) -> None:
    sources = []
    for index in range(2):
        path = tmp_path / f"source_{index}.png"
        Image.new("RGB", (960, 540), (index * 50, 120, 90)).save(path)
        sources.append(path)
    sheet, cells = build_round_overlay_ocr_sheet(sources, tmp_path / "sheet.png")
    assert sheet.exists()
    assert cells == ((0, 0, 900, 220), (0, 220, 900, 220))
    assert Image.open(sheet).size == (900, 440)


def test_assigns_ocr_words_to_their_source_rows(tmp_path: Path) -> None:
    sources = []
    for index in range(2):
        path = tmp_path / f"source_{index}.png"
        Image.new("RGB", (960, 540), "black").save(path)
        sources.append(path)

    payload = {
        "lines": [
            {
                "words": [
                    {"text": "東2局", "x": 100, "y": 60, "width": 150, "height": 60}
                ]
            },
            {
                "words": [
                    {"text": "東3局", "x": 100, "y": 280, "width": 150, "height": 60}
                ]
            },
        ]
    }
    readings = read_round_overlay_batch(
        sources,
        tmp_path / "sheet.png",
        ocr_reader=lambda _: payload,
    )
    assert [value.label for value in readings] == ["東2局", "東3局"]
