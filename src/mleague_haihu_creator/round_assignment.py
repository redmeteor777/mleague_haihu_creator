from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


_ROUND_ID = re.compile(r"^[1-4]z[1-4]-[0-9]+$")
_BASE_COLUMNS = ("snapshot_id", "round_id", "honba", "scene_type", "video_time", "image_path")
_ADDED_COLUMNS = (
    "round_source", "round_status", "round_observation_ref",
    "honba_source", "honba_status",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _round_honba(round_id: str) -> int:
    if not _ROUND_ID.fullmatch(round_id):
        raise ValueError(f"invalid round_id: {round_id}")
    return int(round_id.rsplit("-", 1)[1])


def assign_round_information(
    ledger_path: str | Path,
    observation_path: str | Path,
    *,
    audit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Atomically enrich the canonical snapshot ledger with round observations."""
    ledger = Path(ledger_path)
    observations_file = Path(observation_path)
    before_sha = _sha256(ledger)
    payload = json.loads(observations_file.read_text(encoding="utf-8"))
    observations = payload.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError("observation artifact must contain a non-empty observations list")

    with ledger.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [column for column in _BASE_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"ledger missing columns: {', '.join(missing)}")
        rows = list(reader)
        fields = list(reader.fieldnames or [])

    for column in _ADDED_COLUMNS:
        if column not in fields:
            fields.append(column)

    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(observations):
        try:
            start = float(item["startTime"])
            end = float(item["endTime"])
            round_id = str(item["roundId"])
            honba = int(item["honba"])
            source = str(item["source"])
            reference = str(item.get("observationRef", f"observation:{index}"))
            status = str(item.get("status", "resolved"))
            honba_source = str(item.get("honbaSource", source))
            honba_status = str(item.get("honbaStatus", status))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid round observation at index {index}") from exc
        if end <= start:
            raise ValueError(f"observation {index}: endTime must be after startTime")
        if status == "resolved" and _round_honba(round_id) != honba:
            raise ValueError(f"observation {index}: round_id and honba disagree")
        if status not in {"resolved", "unresolved"}:
            raise ValueError(f"observation {index}: unsupported status {status}")
        if honba_status not in {"resolved", "unresolved"}:
            raise ValueError(f"observation {index}: unsupported honbaStatus {honba_status}")
        normalized.append({"start": start, "end": end, "round_id": round_id, "honba": honba,
                           "source": source, "status": status, "reference": reference,
                           "honba_source": honba_source, "honba_status": honba_status})

    updates = 0
    unresolved = 0
    for row in rows:
        timestamp = float(row["video_time"])
        matches = [item for item in normalized if item["start"] <= timestamp < item["end"]]
        if len(matches) > 1:
            raise ValueError(f"overlapping observations at video_time={timestamp}")
        if matches:
            item = matches[0]
            row["round_id"] = item["round_id"]
            row["honba"] = str(item["honba"])
            row["round_source"] = item["source"]
            row["round_status"] = item["status"]
            row["round_observation_ref"] = item["reference"]
            row["honba_source"] = item["honba_source"]
            row["honba_status"] = item["honba_status"]
            updates += 1
            unresolved += item["status"] == "unresolved"
        else:
            row["round_source"] = ""
            row["round_status"] = "unresolved"
            row["round_observation_ref"] = ""
            row["honba_source"] = ""
            row["honba_status"] = "unresolved"
            unresolved += 1

    ledger.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{ledger.name}.", suffix=".tmp", dir=ledger.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, ledger)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise

    after_sha = _sha256(ledger)
    result = {
        "schemaVersion": 1,
        "artifactType": "snapshot_ledger_round_assignment",
        "ledger": str(ledger.resolve()),
        "observationArtifact": str(observations_file.resolve()),
        "beforeSha256": before_sha,
        "afterSha256": after_sha,
        "rowCount": len(rows),
        "updatedRowCount": updates,
        "unresolvedRowCount": unresolved,
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
    }
    if audit_path is not None:
        target = Path(audit_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def build_round_observations_from_scene_scan(
    scenes_path: str | Path, *, time_offset: float = 0.0, end_time: float | None = None
) -> dict[str, Any]:
    """Convert the existing OCR/cluster scene scan output to round intervals."""
    payload = json.loads(Path(scenes_path).read_text(encoding="utf-8"))
    transitions = payload.get("roundTransitions", [])
    intervals = payload.get("intervals", [])
    if not isinstance(transitions, list) or not isinstance(intervals, list):
        raise ValueError("scene scan artifact has invalid round transition data")
    scene_end_time = max((float(item["endSeconds"]) for item in intervals), default=0.0)
    final_end_time = scene_end_time if end_time is None else end_time - time_offset
    if final_end_time < scene_end_time:
        raise ValueError("end_time must not precede the scene scan end")
    observations: list[dict[str, Any]] = []
    for index, transition in enumerate(transitions):
        start = float(transition["candidateStartSeconds"]) + time_offset
        end = (
            float(transitions[index + 1]["candidateStartSeconds"]) + time_offset
            if index + 1 < len(transitions)
        else final_end_time + time_offset
        )
        if end <= start:
            continue
        round_id = transition.get("expectedRoundId")
        observations.append({
            "startTime": start,
            "endTime": end,
            "roundId": round_id or "",
            "honba": int(transition.get("expectedHonba", 0)),
            "source": "scene_scan_round_ocr" if transition.get("roundLabelSource") == "ocr" else "scene_scan_round_cluster",
            "status": "resolved" if round_id else "unresolved",
            "observationRef": f"roundCluster:{transition.get('roundCluster', index + 1)}",
            "honbaSource": transition.get("honbaSource", "legal_progression"),
            "honbaStatus": "resolved" if round_id else "unresolved",
        })
    return {"schemaVersion": 1, "observations": observations, "manualLabelsUsed": False}
