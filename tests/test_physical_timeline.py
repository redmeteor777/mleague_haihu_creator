from __future__ import annotations

from mleague_haihu_creator.physical_timeline import (
    validate_physical_timeline,
    validate_river_remaining_tile_count,
)


def _evidence(prefix: str) -> list[dict]:
    return [
        {"role": role, "image": f"{prefix}-{role}.jpg"}
        for role in ("before", "action", "after")
    ]


def _event(
    event_ref: str,
    kind: str,
    timestamp: float,
    *,
    draw_source: str | None = None,
) -> dict:
    value = {
        "eventRef": event_ref,
        "kind": kind,
        "timestampSeconds": timestamp,
        "actorCandidates": [0],
        "evidence": _evidence(event_ref),
    }
    if draw_source is not None:
        value["drawSource"] = draw_source
    return value


def test_tsumo_round_count_invariant_passes() -> None:
    timeline = {
        "events": [
            _event("draw-1", "draw", 1.0, draw_source="normal"),
            _event("discard-1", "discard", 2.0),
            _event("draw-2", "draw", 3.0, draw_source="normal"),
        ],
        "terminal": {"kind": "tsumo"},
    }

    result = validate_physical_timeline(timeline, round_id="1z1-0")

    assert result["status"] == "passed"
    assert result["reconstructionEligible"] is True
    assert result["counts"]["turnStartCount"] == 2
    assert result["counts"]["expectedDiscardCount"] == 1


def test_exhaustive_round_requires_one_discard_per_turn_start() -> None:
    timeline = {
        "events": [
            _event("draw-1", "draw", 1.0, draw_source="normal"),
        ],
        "terminal": {"kind": "exhaustive_draw"},
    }

    result = validate_physical_timeline(timeline, round_id="1z1-0")

    assert result["status"] == "rejected"
    assert result["reconstructionEligible"] is False
    assert any(
        value["code"] == "physical_action_count_mismatch"
        for value in result["issues"]
    )
    assert any(
        value["code"] == "exhaustive_draw_river_count_mismatch"
        for value in result["issues"]
    )


def test_chi_starts_turn_without_normal_draw() -> None:
    timeline = {
        "events": [
            _event("draw-1", "draw", 1.0, draw_source="normal"),
            _event("discard-1", "discard", 2.0),
            _event("chi-1", "chi", 3.0),
            _event("discard-2", "discard", 4.0),
        ],
        "terminal": {"kind": "ron"},
    }

    result = validate_physical_timeline(timeline, round_id="1z1-0")

    assert result["status"] == "passed"
    assert result["counts"]["turnStartCount"] == 2


def test_established_kan_requires_rinshan_draw() -> None:
    timeline = {
        "events": [
            _event("draw-1", "draw", 1.0, draw_source="normal"),
            _event("ankan-1", "ankan", 2.0),
            _event("discard-1", "discard", 3.0),
        ],
        "terminal": {"kind": "ron"},
    }

    result = validate_physical_timeline(timeline, round_id="1z1-0")

    assert result["status"] == "needs_review"
    assert any(
        value["code"] == "rinshan_kan_count_mismatch"
        for value in result["issues"]
    )


def test_missing_after_image_blocks_reconstruction() -> None:
    event = _event("draw-1", "draw", 1.0, draw_source="normal")
    event["evidence"] = event["evidence"][:-1]
    timeline = {
        "events": [event],
        "terminal": {"kind": "tsumo"},
    }

    result = validate_physical_timeline(timeline, round_id="1z1-0")

    assert result["status"] == "needs_review"
    assert any(
        value["code"] == "incomplete_action_evidence"
        for value in result["issues"]
    )


def test_duplicate_event_ref_and_time_reversal_are_rejected() -> None:
    timeline = {
        "events": [
            _event("event-1", "draw", 2.0, draw_source="normal"),
            _event("event-1", "discard", 1.0),
        ],
        "terminal": {"kind": "ron"},
    }

    result = validate_physical_timeline(timeline, round_id="1z1-0")

    assert result["status"] == "rejected"
    codes = {value["code"] for value in result["issues"]}
    assert {"duplicate_event_ref", "non_monotonic_action_timestamps"} <= codes


def _discard(
    event_ref: str,
    *,
    outcome: str = "river_persisted",
) -> dict:
    return {
        "eventRef": event_ref,
        "postDiscardOutcome": {"kind": outcome},
    }


def test_river_remaining_count_accepts_east1_synthetic_counts() -> None:
    discards = [_discard(f"discard-{index:02d}") for index in range(56)]
    for index in (3, 14, 28, 45):
        discards[index]["postDiscardOutcome"]["kind"] = "removed_by_call"

    result = validate_river_remaining_tile_count(
        discards,
        completed_kan_count=0,
        terminal_kind="tsumo",
        round_id="1z1-0",
    )

    assert result["status"] == "passed"
    assert result["counts"] == {
        "discardActionCount": 56,
        "removedFromRiverDiscardCount": 4,
        "riverRemainingTileCount": 52,
        "completedKanCount": 0,
        "maximumRiverRemainingTileCount": 70,
    }


def test_river_remaining_count_rejects_upper_bound_excess() -> None:
    result = validate_river_remaining_tile_count(
        [_discard(f"discard-{index:02d}") for index in range(71)],
        completed_kan_count=0,
        terminal_kind="unknown",
        round_id="1z1-0",
    )

    assert result["status"] == "rejected"
    assert result["counts"]["riverRemainingTileCount"] == 71
    assert result["issues"] == [
        {
            "severity": "error",
            "code": "river_remaining_tile_count_exceeds_limit",
            "targetRef": "1z1-0",
            "message": (
                "riverRemainingTileCount must not exceed "
                "70 - completedKanCount; duplicated or false-positive "
                "discard detection is suspected"
            ),
        }
    ]


def test_exhaustive_draw_rejects_non_equal_river_count() -> None:
    result = validate_river_remaining_tile_count(
        [_discard(f"discard-{index:02d}") for index in range(69)],
        completed_kan_count=0,
        terminal_kind="exhaustive_draw",
        round_id="1z1-0",
    )

    assert result["status"] == "rejected"
    assert result["counts"]["riverRemainingTileCount"] == 69
    assert any(
        issue["code"] == "exhaustive_draw_river_count_mismatch"
        and issue["severity"] == "error"
        for issue in result["issues"]
    )


def test_exhaustive_draw_counts_calls_and_kan_before_equality_check() -> None:
    discards = [_discard(f"discard-{index:02d}") for index in range(70)]
    discards[10]["postDiscardOutcome"]["kind"] = "removed_by_call"

    result = validate_river_remaining_tile_count(
        discards,
        completed_kan_count=1,
        terminal_kind="exhaustive_draw",
        round_id="1z1-0",
    )

    assert result["status"] == "passed"
    assert result["counts"]["riverRemainingTileCount"] == 69
    assert result["counts"]["maximumRiverRemainingTileCount"] == 69


def test_physical_timeline_rejects_river_remaining_count_over_limit() -> None:
    events = []
    for index in range(71):
        events.extend(
            [
                _event(
                    f"draw-{index:02d}",
                    "draw",
                    float(index * 2),
                    draw_source="normal",
                ),
                _event(
                    f"discard-{index:02d}",
                    "discard",
                    float(index * 2 + 1),
                ),
            ]
        )

    result = validate_physical_timeline(
        {"events": events, "terminal": {"kind": "ron"}},
        round_id="1z1-0",
    )

    assert result["status"] == "rejected"
    assert result["reconstructionEligible"] is False
    assert any(
        value["code"] == "river_remaining_tile_count_exceeds_limit"
        and value["severity"] == "error"
        for value in result["issues"]
    )
