from __future__ import annotations

import numpy as np

from mleague_haihu_creator.meld_tile_layout import (
    MeldTilePatch,
    classify_four_tile_meld,
    kan_signal_from_meld_layout,
)
from mleague_haihu_creator.tile_classifier import TilePrediction


class _Classifier:
    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        marker = int(rgb[0, 0, 0])
        if marker == 1:
            return [TilePrediction(46, 0.05), TilePrediction(45, 0.30)][:limit]
        return [TilePrediction(46, 0.08), TilePrediction(47, 0.35)][:limit]


def _patch(role: str, marker: int, ref: str) -> MeldTilePatch:
    return MeldTilePatch(role, np.full((8, 8, 3), marker, dtype=np.uint8), ref)  # type: ignore[arg-type]


def test_kakan_layout_uses_three_base_faces_and_stacked_face() -> None:
    layout = classify_four_tile_meld(
        (
            _patch("face", 1, "p1"),
            _patch("sideways_face", 2, "p2"),
            _patch("face", 1, "p3"),
            _patch("stacked_face", 2, "p4"),
        ),
        _Classifier(),
    )

    assert layout.status == "inferred"
    assert layout.candidates[0].tile == 46
    signal = kan_signal_from_meld_layout(layout, actor=1, evidence_ref="layout")
    assert signal is not None
    assert signal.kind == "open_four_tile_meld"


def test_ankan_layout_classifies_from_two_faces_and_two_backs() -> None:
    layout = classify_four_tile_meld(
        (
            _patch("concealed_back", 0, "b1"),
            _patch("face", 1, "f1"),
            _patch("face", 2, "f2"),
            _patch("concealed_back", 0, "b2"),
        ),
        _Classifier(),
    )

    signal = kan_signal_from_meld_layout(layout, actor=0, evidence_ref="ankan")
    assert signal is not None
    assert signal.kind == "concealed_four_tile_meld"
    assert signal.tile == 46


def test_ambiguous_layout_does_not_create_kan_signal() -> None:
    class Ambiguous:
        def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
            return [TilePrediction(45, 0.1), TilePrediction(46, 0.1)]

    layout = classify_four_tile_meld(
        tuple(_patch("face", 1, f"p{index}") for index in range(4)),
        Ambiguous(),
    )

    assert layout.status == "needs_review"
    assert kan_signal_from_meld_layout(layout, actor=0, evidence_ref="amb") is None
