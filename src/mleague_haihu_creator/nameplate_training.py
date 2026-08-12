from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import shutil
from typing import Any, Mapping

from .artifacts import read_json, write_json_atomic


def export_nameplate_training_candidates(
    artifact: Mapping[str, Any],
    output_root: str | Path,
    *,
    match_id: str,
    source_root: str | Path = ".",
    minimum_time_gap_seconds: float = 5.0,
    maximum_per_plate: int = 120,
) -> Path:
    """Export match-local anonymous plate groups for human dataset review.

    Automatic identities are suggestions only.  Files are copied into
    ``review_pending`` and never directly into the accepted training set.
    """

    if artifact.get("artifactType") != "automatic_river_action_candidates":
        raise ValueError("input is not an automatic discard artifact")
    if artifact.get("manualLabelsUsed") not in (None, False):
        raise ValueError("manual labels must not be embedded in source artifact")
    gate = artifact.get("participantIdentityMappingGate", {})
    if gate.get("gatePassed") is not True:
        raise ValueError("participant identity mapping gate is closed")
    if minimum_time_gap_seconds < 0:
        raise ValueError("minimum_time_gap_seconds must be non-negative")
    if maximum_per_plate < 1:
        raise ValueError("maximum_per_plate must be positive")

    target = Path(output_root) / match_id
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"nameplate candidate target is not empty: {target}")
    source_base = Path(source_root)
    for category in ("review_pending", "accepted"):
        for seat in range(4):
            (target / category / f"plate_{seat + 1:02d}").mkdir(
                parents=True, exist_ok=True
            )
    (target / "reject").mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    last_timestamp: dict[int, float] = {}
    counts = [0, 0, 0, 0]
    seen_hashes: set[str] = set()
    events = sorted(
        artifact.get("events", []),
        key=lambda value: (
            float(value.get("timestampSeconds", 0.0)),
            str(value.get("eventRef", "")),
        ),
    )
    for event in events:
        identity = event.get("actorIdentity")
        if not isinstance(identity, Mapping):
            continue
        seat = int(identity["seat"])
        if seat not in range(4) or counts[seat] >= maximum_per_plate:
            continue
        timestamp = float(event.get("timestampSeconds", 0.0))
        if (
            seat in last_timestamp
            and timestamp - last_timestamp[seat] < minimum_time_gap_seconds
        ):
            continue
        readings = event.get("physicalNameplateOcr", {}).get("readings", [])
        evidence_paths = [
            str(path)
            for reading in readings
            for path in reading.get("evidenceImages", [])
        ]
        if not evidence_paths:
            continue
        source = Path(evidence_paths[0])
        if not source.is_absolute():
            source = source_base / source
        if not source.is_file():
            continue
        digest = sha256(source.read_bytes()).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        event_ref = str(event.get("eventRef", f"event-{len(rows) + 1}"))
        filename = (
            f"t{round(timestamp * 1000):010d}_{event_ref}_"
            f"{digest[:10]}{source.suffix.lower()}"
        )
        relative = Path("review_pending") / f"plate_{seat + 1:02d}" / filename
        destination = target / relative
        shutil.copy2(source, destination)
        counts[seat] += 1
        last_timestamp[seat] = timestamp
        rows.append(
            {
                "relativePath": relative.as_posix(),
                "seat": seat,
                "plateGroup": f"plate_{seat + 1:02d}",
                "suggestedPlayer": identity.get("player"),
                "suggestedTeam": identity.get("team"),
                "timestampSeconds": timestamp,
                "eventRef": event_ref,
                "actorResolution": event.get("actorResolution"),
                "sourcePath": str(source),
                "sha256": digest,
                "reviewStatus": "pending",
            }
        )

    manifest = {
        "schemaVersion": 1,
        "artifactType": "nameplate_training_candidates",
        "matchId": match_id,
        "purpose": "match_local_same_different_nameplate_training",
        "labelPolicy": {
            "foldersAreAnonymousMatchLocalGroups": True,
            "automaticGroupsAreTrainingGroundTruth": False,
            "acceptedRequiresHumanReview": True,
            "manualReviewMayNotBeUsedAsAutomaticEvaluation": True,
        },
        "minimumTimeGapSeconds": minimum_time_gap_seconds,
        "maximumPerPlate": maximum_per_plate,
        "perPlateCandidateCount": counts,
        "candidateCount": len(rows),
        "candidates": rows,
        "manualLabelsUsedForExtraction": False,
    }
    return write_json_atomic(target / "manifest.json", manifest)


def export_nameplate_training_candidates_from_file(
    artifact_path: str | Path,
    output_root: str | Path,
    **kwargs: Any,
) -> Path:
    return export_nameplate_training_candidates(
        read_json(artifact_path), output_root, **kwargs
    )
