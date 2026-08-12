import csv
import json
from pathlib import Path

from PIL import Image
import pytest

import tools.build_hand_label_sheets as module


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _make_material(tmp_path: Path, *, omit_last_label: bool = False) -> Path:
    material_root = tmp_path / "material"
    counts = {
        "east1_full_sample": 2,
        "v1": 1,
        "v2": 0,
        "kakan": 0,
        "daiminkan": 0,
        "ankan": 0,
    }
    per_video = {}
    for video_key in module.VIDEO_KEY_ORDER:
        shot_count = counts[video_key]
        per_video[video_key] = {
            "framesScanned": shot_count,
            "framesRejectedByScoreGate": 0,
            "shotCount": shot_count,
        }
        for number in range(1, shot_count + 1):
            observation_ref = module._expected_observation_ref(video_key, number)
            if omit_last_label and video_key == "v1":
                continue
            frame = tmp_path / "frames" / f"{observation_ref}.png"
            frame.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (80 + number * 10, 40), "navy").save(frame)
            _write_json(
                material_root / video_key / observation_ref / "label.json",
                {
                    "observationRef": observation_ref,
                    "videoKey": video_key,
                    "sourceFrames": [str(frame)],
                    "sourceSamplingMethod": (
                        "irregular_keyframe"
                        if video_key == "east1_full_sample"
                        else "uniform_1fps"
                    ),
                    "visibleTileCount": None,
                    "positionTiles": None,
                    "splitValid": None,
                },
            )
    _write_json(
        material_root / "summary.json",
        {
            "perVideo": per_video,
            "totalShotCount": 3,
            "totalLabelFileCount": 3,
        },
    )
    return material_root


def test_builds_ordered_csv_and_contact_sheet_from_synthetic_labels(tmp_path) -> None:
    material_root = _make_material(tmp_path)

    result = module.build_hand_label_sheets(material_root)

    assert result == {
        "labelRowCount": 3,
        "sheetCount": 1,
        "sheetCellCounts": [3],
    }
    csv_path = material_root / "labels.csv"
    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0]) == list(module.CSV_COLUMNS)
    assert [row["observationRef"] for row in rows] == [
        "east1_full_sample_keyframe-0001",
        "east1_full_sample_keyframe-0002",
        "v1_hand-shot-0001",
    ]
    assert all(
        row[field] == ""
        for row in rows
        for field in ("visibleTileCount", "positionTiles", "splitValid")
    )
    assert rows[0]["representativeSourceFrame"].endswith(
        "east1_full_sample_keyframe-0001.png"
    )

    sheet_path = material_root / "contact_sheets/contact_sheet_001.jpg"
    with Image.open(sheet_path) as sheet:
        assert sheet.size == module.SHEET_SIZE
    evidence = json.loads(
        (material_root / "sheets_summary.json").read_text(encoding="utf-8")
    )
    assert evidence["manualLabelsUsed"] is False
    assert evidence["labelsCsv"]["dataRowCount"] == 3
    assert evidence["contactSheets"]["cellCounts"] == [3]


def test_missing_label_fails_without_skipping(tmp_path) -> None:
    material_root = _make_material(tmp_path, omit_last_label=True)

    with pytest.raises(FileNotFoundError):
        module.build_hand_label_sheets(material_root)
