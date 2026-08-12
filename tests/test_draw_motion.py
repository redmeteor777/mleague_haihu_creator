from __future__ import annotations

from mleague_haihu_creator.draw_motion import build_draw_search_windows


def test_draw_windows_exclude_caller_discard_and_include_terminal_tsumo() -> None:
    discards = {
        "manualLabelsUsed": False,
        "events": [
            {"eventRef": "d1", "timestampSeconds": 2.0},
            {"eventRef": "d2", "timestampSeconds": 4.0},
            {"eventRef": "d3", "timestampSeconds": 6.0},
        ],
    }
    calls = {
        "manualLabelsUsed": False,
        "events": [
            {
                "status": "bracketed",
                "callerDiscardEventRef": "d2",
            }
        ],
    }

    result = build_draw_search_windows(
        discards,
        calls,
        round_start_seconds=0.0,
        round_end_seconds=8.0,
        terminal_kind="tsumo",
    )

    assert [value["endingDiscardEventRef"] for value in result] == [
        "d1",
        "d3",
        None,
    ]
    assert [(value["startSeconds"], value["endSeconds"]) for value in result] == [
        (0.0, 2.0),
        (4.0, 6.0),
        (6.0, 8.0),
    ]


def test_draw_window_excludes_discard_evidence_envelopes() -> None:
    discards = {
        "manualLabelsUsed": False,
        "events": [
            {
                "eventRef": "d1",
                "timestampSeconds": 2.0,
                "evidence": [
                    {"role": "before", "timestampSeconds": 1.8},
                    {"role": "action", "timestampSeconds": 2.0},
                    {"role": "after", "timestampSeconds": 2.2},
                ],
            },
            {
                "eventRef": "d2",
                "timestampSeconds": 4.0,
                "evidence": [
                    {"role": "before", "timestampSeconds": 3.8},
                    {"role": "action", "timestampSeconds": 4.0},
                    {"role": "after", "timestampSeconds": 4.2},
                ],
            },
        ],
    }
    calls = {"manualLabelsUsed": False, "events": []}

    result = build_draw_search_windows(
        discards,
        calls,
        round_start_seconds=0.0,
        round_end_seconds=5.0,
        terminal_kind="ron",
    )

    assert [(value["startSeconds"], value["endSeconds"]) for value in result] == [
        (0.0, 1.8),
        (2.2, 3.8),
    ]


def test_non_tsumo_terminal_does_not_add_unobserved_draw_window() -> None:
    discards = {
        "manualLabelsUsed": False,
        "events": [{"eventRef": "d1", "timestampSeconds": 2.0}],
    }
    calls = {"manualLabelsUsed": False, "events": []}

    result = build_draw_search_windows(
        discards,
        calls,
        round_start_seconds=0.0,
        round_end_seconds=8.0,
        terminal_kind="ron",
    )

    assert len(result) == 1
    assert result[0]["endingDiscardEventRef"] == "d1"
