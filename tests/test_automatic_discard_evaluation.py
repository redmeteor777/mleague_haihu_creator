from __future__ import annotations

import mleague_haihu_creator.automatic_discard_evaluation as evaluation


def test_actor_comparison_survives_unavailable_start_kind_reconstruction(
    monkeypatch,
) -> None:
    automatic = {
        "artifactType": "automatic_river_action_candidates",
        "roundId": "round-1",
        "automaticSelection": {"manualLabelsUsed": False},
        "events": [{"actor": 0}, {"actor": 1}],
    }
    raw = {
        "rounds": [
            {"roundId": "round-1", "payload": "ignored-by-mock"}
        ]
    }
    log = [[0, 0, 0]] + [[] for _ in range(15)]
    monkeypatch.setattr(evaluation, "decode_reference_round", lambda value: log)
    monkeypatch.setattr(
        evaluation, "reference_actor_sequences", lambda value, dealer: [[0, 1]]
    )
    monkeypatch.setattr(
        evaluation,
        "reference_turns",
        lambda value: (_ for _ in ()).throw(ValueError("ambiguous call")),
    )

    result = evaluation.compare_automatic_discards_with_raw(automatic, raw)

    assert result["status"] == "exact_match"
    assert result["comparison"]["actorSequenceExactCount"] == 2
    assert result["comparison"]["actorSequenceTotal"] == 2
    assert result["comparison"]["startKindCompared"] is False

