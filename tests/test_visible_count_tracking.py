from mleague_haihu_creator.visible_count_tracking import track_visible_counts


def _observation(ref: str, scores: dict[int, float]) -> dict:
    return {
        "observationRef": ref,
        "verification": {
            "countBestLogScores": {str(count): score for count, score in scores.items()}
        },
    }


def _result(observations: list[dict]) -> dict:
    events = [
        {"eventRef": f"e{index}", "observationRefs": [value["observationRef"]], "startSeconds": float(index)}
        for index, value in enumerate(observations, start=1)
    ]
    return track_visible_counts(
        events_artifact={"roundId": "1z1-0", "events": events},
        class_artifact={
            "events": [
                {"eventRef": value["eventRef"], "plateClass": "green"}
                for value in events
            ]
        },
        recognition_artifacts=[{"observations": observations}],
        class_to_player={"green": 2},
    )


def test_count_drops_are_observations_and_never_inferred_calls() -> None:
    result = _result(
        [
            _observation("o1", {13: -1.3, 10: -2.0}),
            _observation("o2", {13: -2.6, 10: -1.0}),
            _observation("o3", {10: -1.0, 7: -0.35}),
        ]
    )

    assert result["artifactType"] == "visible_count_observations"
    assert result["stateMutationAllowed"] is False
    assert [value["observedFaceCount"] for value in result["players"][0]["events"]] == [13, 10, 7]
    assert "inferredCalls" not in result
    assert all(value["stateMutationAllowed"] is False for value in result["observedCountChanges"])
    assert all("baseTileCount" not in value for value in result["players"][0]["events"])


def test_observed_counts_may_increase_without_a_rule_state_transition() -> None:
    result = _result(
        [
            _observation("o1", {10: -1.0}),
            _observation("o2", {13: -0.1, 10: -2.0}),
        ]
    )

    assert [value["observedFaceCount"] for value in result["players"][0]["events"]] == [10, 13]
    assert result["players"][0]["status"] == "observation_only"
