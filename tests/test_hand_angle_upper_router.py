from __future__ import annotations

import numpy as np

import mleague_haihu_creator.hand_angle_upper_router as subject
from mleague_haihu_creator.hand_angle_router import (
    EMPTY_NAMEPLATE_EVIDENCE,
    NameplateAngleResult,
)


CATALOG = {
    "20260720_1201": (
        "2026-07-20 12-01-33.mp4",
        ("鈴木大介", "本田朋広", "小林剛", "浅井堂岐"),
    ),
    "20260720_1046": (
        "2026-07-20 10-46-21.mp4",
        ("萩原聖人", "瑞原明奈", "東城りお", "醍醐大"),
    ),
}
LEFT_HANDED = frozenset({"鈴木大介"})
RGB = np.zeros((90, 160, 3), dtype=np.uint8)


def test_unresolved_participants_do_not_run_nameplate(monkeypatch) -> None:
    monkeypatch.setattr(
        subject,
        "route_physical_nameplate_angle",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()),
    )
    result = subject.route_participant_nameplate_angle(
        RGB,
        candidate_name="legacy.jpg",
        catalog=CATALOG,
        confirmed_left_handed_players=LEFT_HANDED,
        profile=object(),
    )
    assert result.angle_class == "not_a_hand"
    assert result.reason_code == "participant_catalog_not_resolved"
    assert result.nameplate_result is None


def test_no_left_hander_forces_a_without_running_nameplate(monkeypatch) -> None:
    monkeypatch.setattr(
        subject,
        "route_physical_nameplate_angle",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()),
    )
    result = subject.route_participant_nameplate_angle(
        RGB,
        candidate_name="meld20260720_1046_w001_hand-shot-0001.jpg",
        catalog=CATALOG,
        confirmed_left_handed_players=LEFT_HANDED,
        profile=object(),
    )
    assert result.angle_class == "angle_a"
    assert result.reason_code == "participant_gate_excludes_angle_b"
    assert result.confidence == 1.0
    assert result.nameplate_result is None


def test_left_hander_requires_and_propagates_physical_nameplate(monkeypatch) -> None:
    expected = NameplateAngleResult(
        angle_class="angle_b",
        confidence=0.88,
        evidence=EMPTY_NAMEPLATE_EVIDENCE,
        profile_version="test",
        reason_code=None,
    )
    monkeypatch.setattr(
        subject, "route_physical_nameplate_angle", lambda *_args, **_kwargs: expected
    )
    result = subject.route_participant_nameplate_angle(
        RGB,
        candidate_name="meld20260720_1201_w001_hand-shot-0001.jpg",
        catalog=CATALOG,
        confirmed_left_handed_players=LEFT_HANDED,
        profile=object(),
    )
    assert result.angle_class == "angle_b"
    assert result.reason_code == "physical_nameplate_angle_b"
    assert result.nameplate_result is expected


def test_left_hander_with_unreadable_nameplate_is_not_a_hand(monkeypatch) -> None:
    expected = NameplateAngleResult(
        angle_class="not_a_hand",
        confidence=0.0,
        evidence=EMPTY_NAMEPLATE_EVIDENCE,
        profile_version="test",
        reason_code="nameplate_not_detected",
    )
    monkeypatch.setattr(
        subject, "route_physical_nameplate_angle", lambda *_args, **_kwargs: expected
    )
    result = subject.route_participant_nameplate_angle(
        RGB,
        candidate_name="meld20260720_1201_w001_hand-shot-0001.jpg",
        catalog=CATALOG,
        confirmed_left_handed_players=LEFT_HANDED,
        profile=object(),
    )
    assert result.angle_class == "not_a_hand"
    assert result.reason_code == "nameplate_not_detected"
