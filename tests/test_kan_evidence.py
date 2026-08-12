from __future__ import annotations

from mleague_haihu_creator.kan_evidence import (
    KanSignal,
    apply_resolved_kan_event,
    build_kan_candidate_windows,
    resolve_kan_evidence,
)
from mleague_haihu_creator.liability import LiabilityTracker, MeldEvent
from mleague_haihu_creator.turn_tracking import TurnAction, TurnTracker


def _signal(kind: str, ref: str, **values: object) -> KanSignal:
    return KanSignal(kind=kind, evidence_ref=ref, score=0.95, **values)  # type: ignore[arg-type]


def test_kakan_requires_matching_prior_pon() -> None:
    resolved = resolve_kan_evidence(
        "kan-1",
        (
            _signal("open_four_tile_meld", "meld", actor=1, tile=47),
            _signal("prior_pon", "pon", actor=1, tile=47, direct=False),
            _signal("rinshan_draw", "rinshan", actor=1),
            _signal("dora_indicator_increase", "dora"),
        ),
    )

    assert resolved.status == "inferred"
    assert resolved.selected is not None
    assert resolved.selected.kind == "kakan"
    assert resolved.selected.actor == 1
    assert resolved.selected.tile == 47


def test_daiminkan_is_bound_to_matching_discard_and_target() -> None:
    resolved = resolve_kan_evidence(
        "kan-2",
        (
            _signal("open_four_tile_meld", "meld", actor=2, tile=26),
            _signal("matching_discard", "river", actor=2, tile=26, target=1),
            _signal("rinshan_draw", "rinshan", actor=2),
        ),
    )

    assert resolved.status == "confirmed"
    assert resolved.selected is not None
    assert resolved.selected.kind == "daiminkan"
    assert resolved.selected.target == 1


def test_ankan_uses_concealed_four_signature_without_discard() -> None:
    resolved = resolve_kan_evidence(
        "kan-3",
        (
            _signal("concealed_four_tile_meld", "meld", actor=0, tile=43),
            _signal("dora_indicator_increase", "dora"),
        ),
    )

    assert resolved.status == "confirmed"
    assert resolved.selected is not None
    assert resolved.selected.kind == "ankan"
    assert resolved.selected.target is None


def test_open_four_is_ambiguous_if_history_supports_two_kan_kinds() -> None:
    resolved = resolve_kan_evidence(
        "kan-4",
        (
            _signal("open_four_tile_meld", "meld", actor=3, tile=31),
            _signal("prior_pon", "pon", actor=3, tile=31),
            _signal("matching_discard", "river", actor=3, tile=31, target=2),
            _signal("dora_indicator_increase", "dora"),
        ),
    )

    assert resolved.status == "needs_review"
    assert resolved.selected is None
    assert {value.kind for value in resolved.candidates} == {"kakan", "daiminkan"}
    assert resolved.review_item is not None
    assert resolved.review_item.reason_code == "ambiguous_kan_kind"


def test_dora_and_rinshan_alone_do_not_guess_kan_kind() -> None:
    resolved = resolve_kan_evidence(
        "kan-5",
        (
            _signal("rinshan_draw", "rinshan", actor=0),
            _signal("dora_indicator_increase", "dora"),
        ),
    )

    assert resolved.status == "needs_review"
    assert resolved.selected is None


def test_dora_trigger_builds_lookback_window_and_attaches_insets() -> None:
    dora = {
        "profileId": "m_league_2025_26",
        "increases": [{"timestampSeconds": 58.0, "fromCount": 1, "toCount": 2}],
    }
    insets = {
        "observations": [
            {"timestampSeconds": 37.0, "image": "too-old.jpg"},
            {"timestampSeconds": 44.0, "image": "meld.jpg"},
            {"timestampSeconds": 60.0, "image": "after.jpg"},
            {"timestampSeconds": 64.0, "image": "too-late.jpg"},
        ]
    }

    artifact = build_kan_candidate_windows(dora, insets)

    assert len(artifact["windows"]) == 1
    window = artifact["windows"][0]
    assert window["startSeconds"] == 38.0
    assert window["endSeconds"] == 63.0
    assert [value["image"] for value in window["meldInsetObservations"]] == [
        "meld.jpg",
        "after.jpg",
    ]


def test_resolved_kakan_is_applied_atomically_and_waits_for_rinshan() -> None:
    resolved = resolve_kan_evidence(
        "kan-applied",
        (
            _signal("open_four_tile_meld", "form", actor=0, tile=46),
            _signal("prior_pon", "pon", actor=0, tile=46),
            _signal("dora_indicator_increase", "dora"),
        ),
    )
    turn = TurnTracker(dealer=0)
    turn.apply(TurnAction("draw", 0, 46))
    liability = LiabilityTracker()
    liability.record(MeldEvent("pon-prior", "pon", 0, 46, target=2))

    applied = apply_resolved_kan_event(
        resolved, turn_tracker=turn, liability_tracker=liability
    )

    assert applied is not None
    assert applied.turn_tracker.phase == "wait_rinshan"
    assert applied.turn_tracker.kan_count == 1
    assert turn.phase == "wait_discard"
    assert turn.kan_count == 0


def test_needs_review_kan_is_not_applied() -> None:
    resolved = resolve_kan_evidence(
        "kan-review",
        (_signal("dora_indicator_increase", "dora"),),
    )

    assert apply_resolved_kan_event(
        resolved,
        turn_tracker=TurnTracker(dealer=0),
        liability_tracker=LiabilityTracker(),
    ) is None
