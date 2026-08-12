from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
from copy import deepcopy

from .artifacts import write_json_atomic


def bracket_calls_with_discard_motions(
    discard_motions: Mapping[str, Any],
    meld_insets: Mapping[str, Any],
) -> dict[str, Any]:
    """Bracket each new meld content state by target and caller discards.

    M.League exposes a called meld before the caller discards.  Therefore the
    last discard before a newly observed meld state is the target-discard
    candidate, and the first discard after it is the caller-discard candidate.
    This stage does not classify call kind, tile or actor.
    """

    if discard_motions.get("manualLabelsUsed") is not False:
        raise ValueError("discard motion artifact must forbid manual labels")
    if meld_insets.get("manualLabelsUsed") is not False:
        raise ValueError("meld inset artifact must forbid manual labels")

    discards = sorted(
        discard_motions.get("events", []),
        key=lambda value: float(value["timestampSeconds"]),
    )
    states = sorted(
        meld_insets.get("contentStates", []),
        key=lambda value: float(value["firstSeenAt"]),
    )
    events = []
    unresolved = 0
    for number, state in enumerate(states, start=1):
        exposure = float(state["firstSeenAt"])
        before = [
            value
            for value in discards
            if float(value["timestampSeconds"]) < exposure
        ]
        after = [
            value
            for value in discards
            if float(value["timestampSeconds"]) > exposure
        ]
        target = before[-1] if before else None
        caller_discard = after[0] if after else None
        status = (
            "bracketed"
            if target is not None and caller_discard is not None
            else "unresolved"
        )
        unresolved += int(status == "unresolved")
        events.append(
            {
                "eventRef": f"call-bracket-{number:04d}",
                "contentStateRef": state.get("contentStateRef"),
                "exposureTimestampSeconds": exposure,
                "targetDiscardEventRef": (
                    None if target is None else target.get("eventRef")
                ),
                "targetDiscardTimestampSeconds": (
                    None
                    if target is None
                    else float(target["timestampSeconds"])
                ),
                "callerDiscardEventRef": (
                    None
                    if caller_discard is None
                    else caller_discard.get("eventRef")
                ),
                "callerDiscardTimestampSeconds": (
                    None
                    if caller_discard is None
                    else float(caller_discard["timestampSeconds"])
                ),
                "callKind": "unknown",
                "callerCandidates": [0, 1, 2, 3],
                "targetActorCandidates": [0, 1, 2, 3],
                "status": status,
                "manualLabelsUsed": False,
            }
        )

    return {
        "schemaVersion": 1,
        "artifactType": "automatic_call_discard_brackets",
        "roundId": discard_motions.get("roundId"),
        "events": events,
        "summary": {
            "meldStateCount": len(states),
            "bracketedCount": len(states) - unresolved,
            "unresolvedCount": unresolved,
            "status": "observed" if states and unresolved == 0 else "needs_review",
        },
        "limitations": [
            "call kind, tile, caller and target actor are not classified",
            "a content-state cluster is assumed to represent one new meld transition",
        ],
        "manualLabelsUsed": False,
    }


def write_call_discard_brackets(
    discard_motions: Mapping[str, Any],
    meld_insets: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    return write_json_atomic(
        output_path,
        bracket_calls_with_discard_motions(discard_motions, meld_insets),
    )


def annotate_discard_outcomes_with_calls(
    discard_motions: Mapping[str, Any],
    call_brackets: Mapping[str, Any],
) -> dict[str, Any]:
    """Explain target-discard removal using later automatic meld exposure."""

    if discard_motions.get("manualLabelsUsed") is not False:
        raise ValueError("discard motion artifact must forbid manual labels")
    if call_brackets.get("manualLabelsUsed") is not False:
        raise ValueError("call bracket artifact must forbid manual labels")

    result = deepcopy(dict(discard_motions))
    bracket_by_target: dict[str, list[Mapping[str, Any]]] = {}
    for bracket in call_brackets.get("events", []):
        target = bracket.get("targetDiscardEventRef")
        if target is not None and bracket.get("status") == "bracketed":
            bracket_by_target.setdefault(str(target), []).append(bracket)

    resolved = 0
    call_explained = 0
    persistent_only = 0
    for event in result.get("events", []):
        brackets = bracket_by_target.get(str(event.get("eventRef")), [])
        if brackets:
            event["postDiscardOutcome"] = {
                "kind": "removed_by_call",
                "callBracketRefs": [value["eventRef"] for value in brackets],
                "callKind": "unknown",
                "status": "observed_transition",
                "manualLabelsUsed": False,
            }
            call_explained += 1
            resolved += 1
        elif event.get("evidenceComplete") is True:
            event["postDiscardOutcome"] = {
                "kind": "river_persisted",
                "status": "observed",
                "manualLabelsUsed": False,
            }
            persistent_only += 1
            resolved += 1
        else:
            event["postDiscardOutcome"] = {
                "kind": "unresolved_after_context",
                "status": "needs_review",
                "manualLabelsUsed": False,
            }

    event_count = len(result.get("events", []))
    result["artifactType"] = "discard_motions_with_call_outcomes"
    result["callOutcomeSummary"] = {
        "eventCount": event_count,
        "resolvedOutcomeCount": resolved,
        "callExplainedCount": call_explained,
        "persistentOnlyCount": persistent_only,
        "unresolvedOutcomeCount": event_count - resolved,
    }
    result["manualLabelsUsed"] = False
    return result


def write_discard_outcomes_with_calls(
    discard_motions: Mapping[str, Any],
    call_brackets: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    return write_json_atomic(
        output_path,
        annotate_discard_outcomes_with_calls(discard_motions, call_brackets),
    )
