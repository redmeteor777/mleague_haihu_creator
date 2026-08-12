from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .artifacts import write_json_atomic
from .nameplate_classifier import (
    descriptor_distance,
    extract_nameplate_patch,
    nameplate_descriptor,
)
from .season_profile import BroadcastVisionProfile


def _read_descriptor(
    path: Path,
    profile: BroadcastVisionProfile,
) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return nameplate_descriptor(
        extract_nameplate_patch(rgb, normalized_box=profile.identity_roi)
    )


def _actor_prototypes(
    discard_artifact: Mapping[str, Any],
    profile: BroadcastVisionProfile,
) -> dict[int, np.ndarray]:
    root = Path(str(discard_artifact["sourceActionScan"])).parent
    values: dict[int, list[np.ndarray]] = {value: [] for value in range(4)}
    for event in discard_artifact.get("events", []):
        actor = int(event["actor"])
        evidence = list(event.get("evidence", []))
        if not evidence:
            continue
        values[actor].append(
            _read_descriptor(root / str(evidence[0]["image"]), profile)
        )
    if any(not actor_values for actor_values in values.values()):
        raise ValueError("all four actors require discard nameplate evidence")
    return {
        actor: np.median(np.stack(actor_values), axis=0).astype(np.float32)
        for actor, actor_values in values.items()
    }


def align_meld_states_to_discard_turns(
    discard_artifact: Mapping[str, Any],
    meld_artifact: Mapping[str, Any],
    *,
    profile: BroadcastVisionProfile,
) -> dict[str, Any]:
    """Promote persistent meld states to call starts on discard turns.

    The first observation of a persistent inset may lag the call.  Its owner is
    classified from the physical nameplate, then the latest preceding discard
    by that owner inside the detector-provided search window is the caller's
    post-call discard.
    """

    if (
        discard_artifact.get("automaticSelection", {}).get("manualLabelsUsed")
        is not False
    ):
        raise ValueError("discard artifact must explicitly forbid manual labels")
    prototypes = _actor_prototypes(discard_artifact, profile)
    events = [dict(value) for value in discard_artifact.get("events", [])]
    for event in events:
        event["turnStart"] = {
            "kind": "draw",
            "status": "inferred",
            "method": "default_between_consecutive_discard_events",
        }

    calls = []
    used_event_refs: set[str] = set()
    for state in sorted(
        meld_artifact.get("contentStates", []),
        key=lambda value: float(value["firstSeenAt"]),
    ):
        representative = Path(str(state["representativeImage"]))
        descriptor = _read_descriptor(representative, profile)
        distances = sorted(
            (
                descriptor_distance(descriptor, prototype),
                actor,
            )
            for actor, prototype in prototypes.items()
        )
        best_distance, actor = distances[0]
        second_distance = distances[1][0]
        window = state["candidateFineScanWindow"]
        start = float(window["startSeconds"])
        first_seen = float(state["firstSeenAt"])
        candidates = [
            (index, event)
            for index, event in enumerate(events)
            if start <= float(event["timestampSeconds"]) < first_seen
            and int(event["actor"]) == actor
            and str(event["eventRef"]) not in used_event_refs
        ]
        if not candidates:
            calls.append(
                {
                    "contentStateRef": state["contentStateRef"],
                    "ownerActor": actor,
                    "status": "unresolved",
                    "reason": "no preceding owner discard in fine-scan window",
                }
            )
            continue
        event_index, caller_discard = candidates[-1]
        if event_index == 0:
            raise ValueError("call discard cannot be the first discard event")
        target_discard = events[event_index - 1]
        target = int(target_discard["actor"])
        normal_successor = (target + 1) % 4
        kind_candidates = (
            ["chi", "pon", "daiminkan"]
            if actor == normal_successor
            else ["pon", "daiminkan"]
        )
        caller_discard["turnStart"] = {
            "kind": "call",
            "kindCandidates": kind_candidates,
            "target": target,
            "targetDiscardEventRef": target_discard["eventRef"],
            "contentStateRef": state["contentStateRef"],
            "status": "inferred",
            "method": "persistent_meld_owner_latest_preceding_discard",
        }
        used_event_refs.add(str(caller_discard["eventRef"]))
        calls.append(
            {
                "contentStateRef": state["contentStateRef"],
                "firstSeenAt": first_seen,
                "ownerActor": actor,
                "ownerDistance": round(best_distance, 6),
                "ownerMargin": round(second_distance - best_distance, 6),
                "callerDiscardEventRef": caller_discard["eventRef"],
                "callerDiscardAt": caller_discard["timestampSeconds"],
                "targetActor": target,
                "targetDiscardEventRef": target_discard["eventRef"],
                "kindCandidates": kind_candidates,
                "status": "inferred",
            }
        )

    resolved = sum(value["status"] == "inferred" for value in calls)
    return {
        "schemaVersion": 1,
        "artifactType": "automatic_discard_turn_starts",
        "roundId": discard_artifact.get("roundId"),
        "sourceDiscardArtifact": discard_artifact.get("artifactType"),
        "sourceMeldArtifact": meld_artifact.get("artifactType"),
        "events": events,
        "calls": calls,
        "summary": {
            "discardTurnCount": len(events),
            "drawStartCount": sum(
                value["turnStart"]["kind"] == "draw" for value in events
            ),
            "callStartCount": sum(
                value["turnStart"]["kind"] == "call" for value in events
            ),
            "meldStateCount": len(meld_artifact.get("contentStates", [])),
            "resolvedMeldStateCount": resolved,
            "status": (
                "inferred"
                if resolved == len(meld_artifact.get("contentStates", []))
                else "needs_review"
            ),
        },
        "generationPolicy": {
            "rawUsedForGeneration": False,
            "manualLabelsUsed": False,
        },
    }


def write_aligned_meld_turn_starts(
    discard_artifact: Mapping[str, Any],
    meld_artifact: Mapping[str, Any],
    *,
    profile: BroadcastVisionProfile,
    output_path: str | Path,
) -> Path:
    return write_json_atomic(
        output_path,
        align_meld_states_to_discard_turns(
            discard_artifact,
            meld_artifact,
            profile=profile,
        ),
    )
