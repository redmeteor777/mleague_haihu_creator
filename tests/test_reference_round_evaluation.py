from __future__ import annotations

from mleague_haihu_creator.reference_round_evaluation import (
    _observed_face_count,
    align_actor_sequences,
    call_count_by_player,
    concealed_hand_states,
    normalize_tile,
    reference_turns,
    reference_actor_sequences,
)


def _log() -> list[object]:
    log: list[object] = [None] * 17
    log[4] = [46, 46, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    log[5] = ["4646p46", 23]
    log[6] = [11, 60]
    for base in (7, 10, 13):
        log[base] = [11] * 13
        log[base + 1] = []
        log[base + 2] = []
    return log


def test_normalize_red_fives() -> None:
    assert [normalize_tile(value) for value in (51, 52, 53)] == [15, 25, 35]


def test_legacy_selected_count_is_not_reused_as_an_image_observation() -> None:
    assert _observed_face_count({"visibleTileCount": 10}) is None
    assert _observed_face_count({"observedFaceCount": 10}) == 10


def test_call_counts_and_concealed_states() -> None:
    log = _log()
    assert call_count_by_player(log) == [1, 0, 0, 0]
    states = concealed_hand_states(log, 0)
    assert len(states[0]) == 13
    assert len(states[1]) == 11
    assert len(states[2]) == 10
    assert len(states[3]) == 11
    assert len(states[4]) == 10


def test_actor_sequence_alignment_keeps_calls_and_marks_missing_turns() -> None:
    assert align_actor_sequences([0, 1, 3], [0, 1, 2, 3]) == [
        (0, 0), (1, 1), (None, 2), (2, 3)
    ]


def test_reference_turns_interleaves_a_pon_after_matching_discard() -> None:
    log: list[object] = [None] * 17
    for base in (4, 7, 10, 13):
        log[base] = [11] * 13
        log[base + 1] = []
        log[base + 2] = []
    log[4] = [46, *([12] * 12)]
    log[5] = [13]
    log[6] = [46]
    log[7] = [46, 46, *([11] * 11)]
    log[8] = ["4646p46"]
    log[9] = [11]

    turns = reference_turns(log)

    assert [(value["actor"], value["kind"]) for value in turns] == [
        (0, "draw"), (1, "call")
    ]


def test_actor_sequence_does_not_attach_pon_to_earlier_same_tile() -> None:
    log: list[object] = [None] * 17
    for base in (4, 7, 10, 13):
        log[base] = [11] * 13
        log[base + 1] = []
        log[base + 2] = []
    log[5] = [12, 13]
    log[6] = [32, 31]
    log[8] = [14, 15]
    log[9] = [21, 32]
    log[11] = [16, "3232p32"]
    log[12] = [23, 24]
    log[14] = [17]
    log[15] = [25]

    sequences = reference_actor_sequences(log, dealer=0)

    assert sequences == [[0, 1, 2, 3, 0, 1, 2]]
