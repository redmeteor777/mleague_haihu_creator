import json
from pathlib import Path

from PIL import Image

import tools.inventory_hand_band_training_assets as module


def _directories(root) -> None:
    for label in module.SOURCE_LABELS:
        (root / label).mkdir(parents=True)


def _image(path, *, size=(480, 270), color=(255, 255, 255)) -> None:
    Image.new("RGB", size, color).save(path)


def test_inventory_detects_duplicates_contamination_and_near_duplicates(tmp_path) -> None:
    source = tmp_path / "sort_by_count"
    _directories(source)
    _image(source / "count_13_14" / "shot-001.jpg", color=(1, 2, 3))
    (source / "count_10_11" / "shot-004.jpg").write_bytes(
        (source / "count_13_14" / "shot-001.jpg").read_bytes()
    )
    _image(source / "count_7_8" / "shot-007.jpg", color=(4, 5, 6))
    _image(source / "exclude" / "wrong-020.jpg", size=(320, 180))
    (source / "not_a_hand" / "broken-001.jpg").write_bytes(b"not an image")
    nested = source / "b_side" / "nested"
    nested.mkdir()
    _image(nested / "other.png")
    output = tmp_path / "inventory"

    artifact = module.inventory_assets(
        source_root=source,
        output_root=output,
        source_root_display="tmp/hand_label_material/sort_by_count",
    )

    assert artifact["totalFiles"] == 6
    assert artifact["manualLabelsUsed"] is True
    assert artifact["automaticEvaluationEligible"] is False
    assert artifact["goalDecisionEligible"] is False
    records = {record["relativePath"]: record for record in artifact["records"]}
    assert records["count_13_14/shot-001.jpg"]["duplicateGroupId"] == 1
    assert records["count_10_11/shot-004.jpg"]["duplicateGroupId"] == 1
    assert records["count_13_14/shot-001.jpg"]["nearDuplicateGroupId"] == 1
    assert records["count_10_11/shot-004.jpg"]["nearDuplicateGroupId"] == 1
    assert records["count_7_8/shot-007.jpg"]["nearDuplicateGroupId"] == 1
    assert records["exclude/wrong-020.jpg"]["contaminationReason"] == (
        "unexpected_dimensions"
    )
    assert records["not_a_hand/broken-001.jpg"]["contaminationReason"] == "read_error"
    assert records["b_side/nested/other.png"]["nearDuplicateGroupId"] is None
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8")) == artifact
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "| 完全重複 | 1 | 2 |" in summary
    assert "| 近接重複候補 | 1 | 3 |" in summary
    assert "| **合計** | **2** |" in summary


def test_near_duplicate_chains_split_at_difference_greater_than_three(tmp_path) -> None:
    source = tmp_path / "sort_by_count"
    _directories(source)
    for index in (1, 4, 7, 11, 14, 20):
        _image(
            source / "count_13_14" / f"same-{index:03d}.jpg",
            color=(index, 0, 0),
        )
    output = tmp_path / "inventory"

    artifact = module.inventory_assets(source_root=source, output_root=output)

    by_name = {Path(record["relativePath"]).name: record for record in artifact["records"]}
    assert {by_name[f"same-{index:03d}.jpg"]["nearDuplicateGroupId"] for index in (1, 4, 7)} == {1}
    assert {by_name[f"same-{index:03d}.jpg"]["nearDuplicateGroupId"] for index in (11, 14)} == {2}
    assert by_name["same-020.jpg"]["nearDuplicateGroupId"] is None
