from __future__ import annotations

import numpy as np

from mleague_haihu_creator.physical_nameplate_ocr import (
    candidate_name_similarity,
    read_physical_nameplate,
)


def test_candidate_name_similarity_uses_resolved_four_choice_names() -> None:
    assert candidate_name_similarity("KONAMI 高宮まり", "高宮まり") == 1.0
    assert candidate_name_similarity("中田花芥", "中田花奈") > 0.7
    assert candidate_name_similarity("", "竹内元太") == 0.0


def test_nameplate_ocr_requires_score_and_unique_margin(tmp_path) -> None:
    payloads = iter(
        [{"text": "高宮まり"}] + [{"text": ""}] * 11
    )
    result = read_physical_nameplate(
        np.zeros((100, 200, 3), dtype=np.uint8),
        tmp_path,
        evidence_stem="event-1",
        roi=(0.1, 0.1, 0.9, 0.9),
        players=("高宮まり", "永井孝典", "中田花奈", "竹内元太"),
        ocr_reader=lambda _: next(payloads),
    )

    assert result.player == "高宮まり"
    assert result.status == "resolved"
    assert result.margin == 1.0


def test_nameplate_ocr_rejects_empty_ocr(tmp_path) -> None:
    result = read_physical_nameplate(
        np.zeros((100, 200, 3), dtype=np.uint8),
        tmp_path,
        evidence_stem="event-2",
        roi=(0.1, 0.1, 0.9, 0.9),
        players=("高宮まり", "永井孝典", "中田花奈", "竹内元太"),
        ocr_reader=lambda _: {"text": ""},
    )

    assert result.player is None
    assert result.status == "unresolved"
