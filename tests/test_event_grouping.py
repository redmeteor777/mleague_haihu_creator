from __future__ import annotations

from mleague_haihu_creator.event_grouping import group_hand_events


def _shot(ref: str, start: float, end: float, color: str | None, box: list[int]) -> dict:
    return {
        "shotId": ref,
        "startSeconds": start,
        "endSeconds": end,
        "representative": {"image": f"{ref}.jpg", "handBox": box},
        "subjectObservation": {"nameplateColor": color},
    }


def _recognition(*refs: str, empty: tuple[str, ...] = ()) -> dict:
    return {
        "roundId": "1z1-0",
        "observations": [
            {
                "observationRef": ref,
                "handCandidates": [] if ref in empty else [{"tiles": [11] * 13}],
            }
            for ref in refs
        ],
    }


def test_groups_adjacent_movement_phases_but_splits_color_change() -> None:
    shots = {
        "shots": [
            _shot("a", 1.0, 1.5, "green", [100, 200, 900, 460]),
            _shot("b", 2.0, 2.5, "green", [102, 210, 900, 460]),
            _shot("c", 3.0, 3.5, "blue", [101, 205, 900, 460]),
        ]
    }

    result = group_hand_events(shots, _recognition("a", "b", "c"))

    assert [value["observationRefs"] for value in result["events"]] == [
        ["a", "b"],
        ["c"],
    ]
    assert result["summary"]["mergedObservationCount"] == 1


def test_excludes_non_hand_observation_and_does_not_bridge_it() -> None:
    shots = {
        "shots": [
            _shot("a", 1.0, 1.5, "green", [100, 200, 900, 460]),
            _shot("wide", 2.0, 2.0, None, [0, 0, 900, 500]),
            _shot("b", 2.5, 3.0, "green", [100, 200, 900, 460]),
        ]
    }

    result = group_hand_events(
        shots,
        _recognition("a", "wide", "b", empty=("wide",)),
    )

    assert result["excludedObservations"][0]["observationRef"] == "wide"
    assert [value["observationRefs"] for value in result["events"]] == [["a"], ["b"]]
