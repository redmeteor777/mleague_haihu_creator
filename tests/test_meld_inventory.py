from __future__ import annotations

import pytest

from mleague_haihu_creator.meld_inventory import build_meld_inventory


def _meld(kind: str, tiles: list[int], actor: int = 2) -> dict:
    return {
        "actorCandidates": [actor],
        "kindCandidates": [kind],
        "tileCandidates": [tiles],
        "sourceRegion": f"player-{actor}",
    }


def _observation(ref: str, timestamp: float, melds: list[dict]) -> dict:
    return {
        "observationRef": ref,
        "timestampSeconds": timestamp,
        "inventoryObservable": True,
        "melds": melds,
    }


def test_rejects_unclassified_meld_inset_observations_with_clear_error() -> None:
    with pytest.raises(
        ValueError, match="requires classified complete meld snapshots"
    ):
        build_meld_inventory(
            {
                "artifactType": "meld_inset_observations",
                "observations": [
                    {
                        "frameIndex": 1,
                        "timestampSeconds": 10.0,
                    }
                ],
            }
        )


def test_repeated_stable_meld_is_counted_as_one_event() -> None:
    pon = _meld("pon", [46, 46, 46])
    result = build_meld_inventory(
        {
            "roundId": "1z1-0",
            "roundStartSeconds": 10.0,
            "observations": [
                _observation("empty-1", 10.0, []),
                _observation("empty-2", 11.0, []),
                _observation("pon-1", 20.0, [pon]),
                _observation("pon-2", 21.0, [pon]),
                _observation("pon-3", 22.0, [pon]),
            ],
        }
    )

    assert result["summary"]["eventCount"] == 1
    assert result["events"][0]["kindCandidates"] == ["pon"]
    assert result["events"][0]["lastAbsentAt"] == 11.0
    assert result["events"][0]["firstSeenAt"] == 20.0
    assert result["fineScanWindows"] == [
        {"eventRef": "meld-event-0001", "startSeconds": 8.0, "endSeconds": 23.0}
    ]


def test_pon_to_quad_is_one_kakan_upgrade() -> None:
    pon = _meld("pon", [45, 45, 45], actor=1)
    quad = _meld("unknown", [45, 45, 45, 45], actor=1)
    result = build_meld_inventory(
        {
            "observations": [
                _observation("pon-1", 10.0, [pon]),
                _observation("pon-2", 11.0, [pon]),
                _observation("quad-1", 30.0, [quad]),
                _observation("quad-2", 31.0, [quad]),
            ]
        }
    )

    assert [event["transition"] for event in result["events"]] == ["added", "upgraded"]
    assert result["events"][1]["kindCandidates"] == ["kakan"]
    assert result["summary"]["upgradeCount"] == 1
    assert len(result["acceptedMelds"]) == 1


def test_disappearance_creates_anomaly_but_never_removes_accepted_meld() -> None:
    chi = _meld("chi", [23, 24, 25], actor=3)
    result = build_meld_inventory(
        {
            "observations": [
                _observation("chi-1", 10.0, [chi]),
                _observation("chi-2", 11.0, [chi]),
                _observation("hidden-1", 20.0, []),
                _observation("hidden-2", 21.0, []),
            ]
        }
    )

    assert result["summary"]["eventCount"] == 1
    assert result["summary"]["anomalyCount"] == 1
    assert len(result["acceptedMelds"]) == 1
    assert result["anomalies"][0]["stateMutationAllowed"] is False


def test_single_frame_false_positive_does_not_become_event() -> None:
    false_pon = _meld("pon", [47, 47, 47])
    result = build_meld_inventory(
        {
            "observations": [
                _observation("empty-1", 1.0, []),
                _observation("empty-2", 2.0, []),
                _observation("false", 3.0, [false_pon]),
                _observation("empty-3", 4.0, []),
                _observation("empty-4", 5.0, []),
            ]
        }
    )

    assert result["events"] == []


def test_unresolved_pon_keeps_all_caller_target_pairs() -> None:
    pon = {
        "actorCandidates": [0, 1, 2, 3],
        "kindCandidates": ["pon"],
        "tileCandidates": [[46, 46, 46]],
        "ownerClassCandidates": ["meld-owner-A"],
    }
    result = build_meld_inventory(
        {
            "observations": [
                _observation("pon-1", 10.0, [pon]),
                _observation("pon-2", 11.0, [pon]),
            ]
        }
    )

    event = result["events"][0]
    assert event["ownerClassCandidates"] == ["meld-owner-A"]
    assert len(event["callerTargetCandidates"]) == 12
    assert {tuple((item["actor"], item["target"])) for item in event["callerTargetCandidates"]} == {
        (actor, target)
        for actor in range(4)
        for target in range(4)
        if actor != target
    }


def test_chi_relationship_restricts_target_but_not_caller_identity() -> None:
    chi = {
        "actorCandidates": [0, 1, 2, 3],
        "kindCandidates": ["chi"],
        "tileCandidates": [[23, 24, 25]],
    }
    result = build_meld_inventory(
        {
            "observations": [
                _observation("chi-1", 10.0, [chi]),
                _observation("chi-2", 11.0, [chi]),
            ]
        }
    )

    assert {
        (item["actor"], item["target"])
        for item in result["events"][0]["callerTargetCandidates"]
    } == {(0, 3), (1, 0), (2, 1), (3, 2)}


def test_visual_target_candidates_intersect_pair_generation() -> None:
    pon = {
        "actorCandidates": [1, 2],
        "targetCandidates": [0, 2],
        "kindCandidates": ["pon"],
        "tileCandidates": [[45, 45, 45]],
    }
    result = build_meld_inventory(
        {
            "observations": [
                _observation("pon-1", 10.0, [pon]),
                _observation("pon-2", 11.0, [pon]),
            ]
        }
    )

    assert {
        (item["actor"], item["target"])
        for item in result["events"][0]["callerTargetCandidates"]
    } == {(1, 0), (1, 2), (2, 0)}
