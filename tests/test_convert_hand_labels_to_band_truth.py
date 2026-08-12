import json

import pytest

import tools.convert_hand_labels_to_band_truth as module


def _create_fixed_directories(root) -> None:
    for band in module.BAND_TO_POSSIBLE_COUNTS:
        (root / band).mkdir(parents=True, exist_ok=True)


def test_converts_only_fixed_folders_to_sorted_band_truth(tmp_path) -> None:
    sort_root = tmp_path / "sort_by_count"
    _create_fixed_directories(sort_root)
    samples = {
        "count_13_14": "z-last.jpg",
        "count_10_11": "b-second.png",
        "count_7_8": "g-seven.jpeg",
        "count_4_5": "d-four.jpg",
        "count_1_2": "a-first.jpg",
        "not_a_hand": "n-not-hand.jpg",
        "skip_ambiguous": "s-skip.jpg",
    }
    for band, filename in samples.items():
        (sort_root / band / filename).write_bytes(b"image")
    ignored = sort_root / "_unsorted"
    ignored.mkdir()
    (ignored / "z-last.jpg").write_bytes(b"ignored duplicate")
    output = tmp_path / "hand_label_band_truth.json"

    artifact = module.convert_hand_labels_to_band_truth(
        sort_root=sort_root,
        output_path=output,
    )

    assert artifact["schemaVersion"] == 1
    assert artifact["manualLabelsUsed"] is True
    assert artifact["productionInputEligible"] is False
    assert artifact["note"] == (
        "枚数帯までの人手ラベル。正確な枚数（例: 13か14か）は未確定であり、"
        "visibleTileCountとしてそのまま使用できない。"
    )
    records = artifact["records"]
    assert [record["observationRef"] for record in records] == sorted(
        path.rsplit(".", 1)[0] for path in samples.values()
    )
    by_band = {record["band"]: record for record in records}
    assert by_band["count_13_14"]["possibleVisibleTileCounts"] == [13, 14]
    assert by_band["count_10_11"]["possibleVisibleTileCounts"] == [10, 11]
    assert by_band["count_7_8"]["possibleVisibleTileCounts"] == [7, 8]
    assert by_band["count_4_5"]["possibleVisibleTileCounts"] == [4, 5]
    assert by_band["count_1_2"]["possibleVisibleTileCounts"] == [1, 2]
    assert by_band["not_a_hand"]["possibleVisibleTileCounts"] == []
    assert by_band["skip_ambiguous"]["possibleVisibleTileCounts"] == []
    assert json.loads(output.read_text(encoding="utf-8")) == artifact


def test_duplicate_observation_ref_across_fixed_folders_stops_conversion(
    tmp_path,
) -> None:
    sort_root = tmp_path / "sort_by_count"
    _create_fixed_directories(sort_root)
    (sort_root / "count_13_14" / "same.jpg").write_bytes(b"first")
    (sort_root / "not_a_hand" / "same.png").write_bytes(b"second")
    output = tmp_path / "hand_label_band_truth.json"

    with pytest.raises(ValueError, match="multiple fixed label folders"):
        module.convert_hand_labels_to_band_truth(
            sort_root=sort_root,
            output_path=output,
        )

    assert not output.exists()
