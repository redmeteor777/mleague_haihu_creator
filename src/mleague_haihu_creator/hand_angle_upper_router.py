from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hand_angle_participant_gate import (
    ParticipantAngleGate,
    resolve_participant_angle_gate,
)
from .hand_angle_router import (
    AngleClass,
    NameplateAngleResult,
    route_physical_nameplate_angle,
)
from .season_profile import AngleGeometryProfile


@dataclass(frozen=True)
class ParticipantNameplateAngleResult:
    angle_class: AngleClass
    confidence: float
    reason_code: str
    participant_gate: ParticipantAngleGate
    nameplate_result: NameplateAngleResult | None


def route_participant_nameplate_angle(
    rgb: np.ndarray,
    *,
    candidate_name: str,
    catalog: dict[str, tuple[str, tuple[str, ...]]],
    confirmed_left_handed_players: frozenset[str],
    profile: AngleGeometryProfile,
) -> ParticipantNameplateAngleResult:
    """Route A/B using participants first and physical nameplate geometry second.

    A physical-nameplate lookup is unnecessary when the complete participant
    gate proves that no confirmed left-handed player is present.  When angle B
    is possible, the hand-band classifier is deliberately not consulted: only
    the physical nameplate result can select A or B.
    """

    gate = resolve_participant_angle_gate(
        candidate_name,
        catalog=catalog,
        confirmed_left_handed_players=confirmed_left_handed_players,
    )
    if gate.status != "resolved":
        return ParticipantNameplateAngleResult(
            angle_class="not_a_hand",
            confidence=0.0,
            reason_code="participant_catalog_not_resolved",
            participant_gate=gate,
            nameplate_result=None,
        )
    if gate.angle_b_possible is False:
        return ParticipantNameplateAngleResult(
            angle_class="angle_a",
            confidence=1.0,
            reason_code="participant_gate_excludes_angle_b",
            participant_gate=gate,
            nameplate_result=None,
        )

    nameplate = route_physical_nameplate_angle(rgb, profile=profile)
    return ParticipantNameplateAngleResult(
        angle_class=nameplate.angle_class,
        confidence=nameplate.confidence,
        reason_code=(
            f"physical_nameplate_{nameplate.angle_class}"
            if nameplate.reason_code is None
            else nameplate.reason_code
        ),
        participant_gate=gate,
        nameplate_result=nameplate,
    )
