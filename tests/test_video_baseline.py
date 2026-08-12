from tools.build_video_baseline import build_baseline


def test_build_baseline_preserves_video_only_boundary() -> None:
    identity = {"gameId": "g", "date": "2025-09-15"}
    scenes = {
        "roundTransitions": [
            {
                "expectedRoundBaseId": "1z1",
                "expectedRound": "東1局",
                "candidateStartSeconds": 10.5,
                "reason": "signature changed",
            }
        ]
    }

    result = build_baseline(identity, scenes)

    assert result["rounds"][0]["roundId"] == "1z1-0"
    assert result["rounds"][0]["rawPayload"] is None
    assert result["summary"]["rawEligibleRoundCount"] == 0
