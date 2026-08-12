from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping


PhysicalActionKind = Literal[
    "draw",
    "discard",
    "chi",
    "pon",
    "daiminkan",
    "ankan",
    "kakan",
]
DrawSource = Literal["normal", "rinshan"]
RoundTerminalKind = Literal[
    "ron",
    "tsumo",
    "chankan",
    "exhaustive_draw",
    "chombo",
    "unknown",
]
GateSeverity = Literal["error", "review"]

_ACTION_KINDS = frozenset(
    {"draw", "discard", "chi", "pon", "daiminkan", "ankan", "kakan"}
)
_TERMINAL_KINDS = frozenset(
    {"ron", "tsumo", "chankan", "exhaustive_draw", "chombo", "unknown"}
)
_REQUIRED_EVIDENCE_ROLES = frozenset({"before", "action", "after"})


@dataclass(frozen=True)
class PhysicalTimelineIssue:
    severity: GateSeverity
    code: str
    target_ref: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "targetRef": self.target_ref,
            "message": self.message,
        }


@dataclass(frozen=True)
class PhysicalCountSummary:
    normal_draw_count: int
    rinshan_draw_count: int
    discard_count: int
    chi_count: int
    pon_count: int
    daiminkan_count: int
    ankan_count: int
    kakan_count: int
    terminal_without_discard_count: int | None

    @property
    def turn_start_count(self) -> int:
        return (
            self.normal_draw_count
            + self.chi_count
            + self.pon_count
            + self.daiminkan_count
        )

    @property
    def expected_discard_count(self) -> int | None:
        if self.terminal_without_discard_count is None:
            return None
        return self.turn_start_count - self.terminal_without_discard_count

    @property
    def established_kan_count(self) -> int:
        return self.daiminkan_count + self.ankan_count + self.kakan_count

    def to_dict(self) -> dict[str, int | None]:
        return {
            "normalDrawCount": self.normal_draw_count,
            "rinshanDrawCount": self.rinshan_draw_count,
            "discardCount": self.discard_count,
            "chiCount": self.chi_count,
            "ponCount": self.pon_count,
            "daiminkanCount": self.daiminkan_count,
            "ankanCount": self.ankan_count,
            "kakanCount": self.kakan_count,
            "turnStartCount": self.turn_start_count,
            "terminalWithoutDiscardCount": self.terminal_without_discard_count,
            "expectedDiscardCount": self.expected_discard_count,
            "establishedKanCount": self.established_kan_count,
        }


@dataclass(frozen=True)
class RiverRemainingCountSummary:
    discard_action_count: int
    removed_from_river_discard_count: int
    completed_kan_count: int

    @property
    def river_remaining_tile_count(self) -> int:
        return self.discard_action_count - self.removed_from_river_discard_count

    @property
    def maximum_river_remaining_tile_count(self) -> int:
        return 70 - self.completed_kan_count

    def to_dict(self) -> dict[str, int]:
        return {
            "discardActionCount": self.discard_action_count,
            "removedFromRiverDiscardCount": self.removed_from_river_discard_count,
            "riverRemainingTileCount": self.river_remaining_tile_count,
            "completedKanCount": self.completed_kan_count,
            "maximumRiverRemainingTileCount": (
                self.maximum_river_remaining_tile_count
            ),
        }


def _issue(
    severity: GateSeverity,
    code: str,
    target_ref: str,
    message: str,
) -> PhysicalTimelineIssue:
    return PhysicalTimelineIssue(severity, code, target_ref, message)


def _actor_candidates(
    event: Mapping[str, Any],
    *,
    target_ref: str,
    issues: list[PhysicalTimelineIssue],
) -> tuple[int, ...]:
    raw = event.get("actorCandidates")
    if not isinstance(raw, list) or not raw:
        issues.append(
            _issue(
                "review",
                "missing_actor_candidates",
                target_ref,
                "physical action requires at least one actor candidate",
            )
        )
        return ()
    try:
        values = tuple(int(value) for value in raw)
    except (TypeError, ValueError):
        issues.append(
            _issue(
                "error",
                "invalid_actor_candidates",
                target_ref,
                "actorCandidates must contain player slots 0..3",
            )
        )
        return ()
    if len(values) != len(set(values)) or any(value not in range(4) for value in values):
        issues.append(
            _issue(
                "error",
                "invalid_actor_candidates",
                target_ref,
                "actorCandidates must be unique player slots 0..3",
            )
        )
    return values


def _validate_evidence(
    event: Mapping[str, Any],
    *,
    target_ref: str,
    issues: list[PhysicalTimelineIssue],
) -> None:
    evidence = event.get("evidence")
    if not isinstance(evidence, list):
        issues.append(
            _issue(
                "review",
                "missing_action_evidence",
                target_ref,
                "before/action/after evidence frames are required",
            )
        )
        return
    roles = {
        str(value.get("role"))
        for value in evidence
        if isinstance(value, Mapping)
    }
    missing = sorted(_REQUIRED_EVIDENCE_ROLES - roles)
    if missing:
        issues.append(
            _issue(
                "review",
                "incomplete_action_evidence",
                target_ref,
                f"missing evidence roles: {', '.join(missing)}",
            )
        )
    for index, value in enumerate(evidence):
        evidence_ref = f"{target_ref}.evidence[{index}]"
        if not isinstance(value, Mapping):
            issues.append(
                _issue(
                    "error",
                    "invalid_action_evidence",
                    evidence_ref,
                    "evidence entry must be an object",
                )
            )
            continue
        if value.get("role") not in _REQUIRED_EVIDENCE_ROLES:
            issues.append(
                _issue(
                    "error",
                    "invalid_evidence_role",
                    evidence_ref,
                    "evidence role must be before, action, or after",
                )
            )
        if not value.get("image"):
            issues.append(
                _issue(
                    "review",
                    "missing_evidence_image",
                    evidence_ref,
                    "evidence image path is required",
                )
            )


def _terminal_without_discard(kind: str) -> int | None:
    if kind in {"tsumo", "chankan"}:
        return 1
    if kind in {"ron", "exhaustive_draw"}:
        return 0
    return None


def summarize_physical_counts(
    events: Iterable[Mapping[str, Any]],
    *,
    terminal_kind: str,
) -> PhysicalCountSummary:
    counts = {kind: 0 for kind in _ACTION_KINDS}
    normal_draws = 0
    rinshan_draws = 0
    for event in events:
        kind = str(event.get("kind"))
        if kind not in counts:
            continue
        counts[kind] += 1
        if kind == "draw":
            source = str(event.get("drawSource", "normal"))
            if source == "rinshan":
                rinshan_draws += 1
            else:
                normal_draws += 1
    return PhysicalCountSummary(
        normal_draw_count=normal_draws,
        rinshan_draw_count=rinshan_draws,
        discard_count=counts["discard"],
        chi_count=counts["chi"],
        pon_count=counts["pon"],
        daiminkan_count=counts["daiminkan"],
        ankan_count=counts["ankan"],
        kakan_count=counts["kakan"],
        terminal_without_discard_count=_terminal_without_discard(terminal_kind),
    )


def validate_river_remaining_tile_count(
    discard_events: Iterable[Mapping[str, Any]],
    *,
    completed_kan_count: int,
    terminal_kind: str,
    round_id: str,
) -> dict[str, Any]:
    """Validate the physical upper bound for tiles remaining in all rivers.

    ``discard_events`` contains discard actions, including a discard later
    removed by a call.  A removal is counted only when the automatic
    post-discard outcome explicitly says ``removed_by_call`` or
    ``removed_by_ron``.  ``validate_physical_timeline`` integrates its errors
    into the existing reconstruction eligibility gate.
    """

    events = list(discard_events)
    if isinstance(completed_kan_count, bool) or not isinstance(
        completed_kan_count, int
    ):
        raise TypeError("completed_kan_count must be an integer")
    if completed_kan_count < 0:
        raise ValueError("completed_kan_count must be non-negative")

    removed_count = 0
    for event in events:
        if not isinstance(event, Mapping):
            raise TypeError("discard_events must contain objects")
        outcome = event.get("postDiscardOutcome")
        if isinstance(outcome, Mapping) and outcome.get("kind") in {
            "removed_by_call",
            "removed_by_ron",
        }:
            removed_count += 1

    counts = RiverRemainingCountSummary(
        discard_action_count=len(events),
        removed_from_river_discard_count=removed_count,
        completed_kan_count=completed_kan_count,
    )
    issues: list[PhysicalTimelineIssue] = []
    if (
        counts.river_remaining_tile_count
        > counts.maximum_river_remaining_tile_count
    ):
        issues.append(
            _issue(
                "error",
                "river_remaining_tile_count_exceeds_limit",
                round_id,
                "riverRemainingTileCount must not exceed "
                "70 - completedKanCount; duplicated or false-positive "
                "discard detection is suspected",
            )
        )
    if (
        terminal_kind == "exhaustive_draw"
        and counts.river_remaining_tile_count
        != counts.maximum_river_remaining_tile_count
    ):
        issues.append(
            _issue(
                "error",
                "exhaustive_draw_river_count_mismatch",
                round_id,
                "an exhaustive draw requires riverRemainingTileCount to equal "
                "70 - completedKanCount",
            )
        )

    status = "rejected" if issues else "passed"
    return {
        "schemaVersion": 1,
        "artifactType": "river_remaining_tile_count_gate",
        "roundId": round_id,
        "terminalKind": terminal_kind,
        "status": status,
        "counts": counts.to_dict(),
        "issues": [issue.to_dict() for issue in issues],
    }


def validate_physical_timeline(
    timeline: Mapping[str, Any],
    *,
    round_id: str,
) -> dict[str, Any]:
    """Validate observable action structure before hypothesis reconstruction.

    This gate intentionally uses no tile identities and does not infer missing
    events.  A failed gate means the observation pipeline must be revisited;
    beam search must not compensate for the missing or duplicated actions.
    """

    issues: list[PhysicalTimelineIssue] = []
    raw_events = timeline.get("events")
    if not isinstance(raw_events, list):
        raw_events = []
        issues.append(
            _issue(
                "review",
                "missing_physical_events",
                round_id,
                "physicalTimeline.events is required",
            )
        )

    events: list[Mapping[str, Any]] = []
    event_refs: set[str] = set()
    previous_timestamp: float | None = None
    for index, raw_event in enumerate(raw_events):
        target_ref = f"{round_id}.physicalTimeline.events[{index}]"
        if not isinstance(raw_event, Mapping):
            issues.append(
                _issue(
                    "error",
                    "invalid_physical_event",
                    target_ref,
                    "physical event must be an object",
                )
            )
            continue
        events.append(raw_event)
        event_ref = str(raw_event.get("eventRef", ""))
        if not event_ref:
            issues.append(
                _issue("error", "missing_event_ref", target_ref, "eventRef is required")
            )
        elif event_ref in event_refs:
            issues.append(
                _issue(
                    "error",
                    "duplicate_event_ref",
                    target_ref,
                    f"duplicate eventRef: {event_ref}",
                )
            )
        event_refs.add(event_ref)

        kind = str(raw_event.get("kind"))
        if kind not in _ACTION_KINDS:
            issues.append(
                _issue(
                    "error",
                    "unsupported_physical_action",
                    target_ref,
                    f"unsupported physical action kind: {kind}",
                )
            )
        if kind == "draw" and raw_event.get("drawSource", "normal") not in {
            "normal",
            "rinshan",
        }:
            issues.append(
                _issue(
                    "error",
                    "invalid_draw_source",
                    target_ref,
                    "drawSource must be normal or rinshan",
                )
            )
        _actor_candidates(raw_event, target_ref=target_ref, issues=issues)
        _validate_evidence(raw_event, target_ref=target_ref, issues=issues)

        try:
            timestamp = float(raw_event["timestampSeconds"])
        except (KeyError, TypeError, ValueError):
            issues.append(
                _issue(
                    "error",
                    "invalid_action_timestamp",
                    target_ref,
                    "timestampSeconds must be a non-negative number",
                )
            )
            continue
        if timestamp < 0:
            issues.append(
                _issue(
                    "error",
                    "invalid_action_timestamp",
                    target_ref,
                    "timestampSeconds must be a non-negative number",
                )
            )
        if previous_timestamp is not None and timestamp < previous_timestamp:
            issues.append(
                _issue(
                    "error",
                    "non_monotonic_action_timestamps",
                    target_ref,
                    "physical events must be ordered by timestampSeconds",
                )
            )
        previous_timestamp = timestamp

    terminal = timeline.get("terminal")
    if not isinstance(terminal, Mapping):
        terminal_kind = "unknown"
        issues.append(
            _issue(
                "review",
                "missing_physical_terminal",
                round_id,
                "physical round terminal observation is required",
            )
        )
    else:
        terminal_kind = str(terminal.get("kind", "unknown"))
        if terminal_kind not in _TERMINAL_KINDS:
            issues.append(
                _issue(
                    "error",
                    "unsupported_physical_terminal",
                    f"{round_id}.physicalTimeline.terminal",
                    f"unsupported terminal kind: {terminal_kind}",
                )
            )
            terminal_kind = "unknown"

    summary = summarize_physical_counts(events, terminal_kind=terminal_kind)
    if summary.expected_discard_count is None:
        issues.append(
            _issue(
                "review",
                "count_invariant_unavailable",
                round_id,
                "discard invariant is unavailable for chombo or unknown terminal",
            )
        )
    elif summary.discard_count != summary.expected_discard_count:
        issues.append(
            _issue(
                "review",
                "physical_action_count_mismatch",
                round_id,
                "discardCount does not equal "
                "normalDrawCount + chiCount + ponCount + daiminkanCount "
                "- terminalWithoutDiscardCount",
            )
        )
    if summary.rinshan_draw_count != summary.established_kan_count:
        issues.append(
            _issue(
                "review",
                "rinshan_kan_count_mismatch",
                round_id,
                "rinshanDrawCount must equal the number of established kans",
            )
        )

    river_gate = validate_river_remaining_tile_count(
        (event for event in events if event.get("kind") == "discard"),
        completed_kan_count=summary.established_kan_count,
        terminal_kind=terminal_kind,
        round_id=round_id,
    )
    for value in river_gate["issues"]:
        issues.append(
            _issue(
                value["severity"],
                value["code"],
                value["targetRef"],
                value["message"],
            )
        )

    errors = [value for value in issues if value.severity == "error"]
    reviews = [value for value in issues if value.severity == "review"]
    status = "rejected" if errors else "needs_review" if reviews else "passed"
    return {
        "schemaVersion": 1,
        "artifactType": "physical_timeline_gate",
        "roundId": round_id,
        "status": status,
        "reconstructionEligible": status == "passed",
        "counts": summary.to_dict(),
        "summary": {
            "eventCount": len(events),
            "errorCount": len(errors),
            "reviewCount": len(reviews),
        },
        "issues": [value.to_dict() for value in issues],
    }
