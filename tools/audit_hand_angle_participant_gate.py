from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.hand_angle_participant_gate import (  # noqa: E402
    load_catalog_by_recording_minute,
    load_confirmed_left_handed_players,
    resolve_participant_angle_gate,
)


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_participant_gate(
    *, input_dir: Path, video_catalog: Path, player_attributes: Path
) -> dict[str, object]:
    catalog = load_catalog_by_recording_minute(video_catalog)
    left_handed = load_confirmed_left_handed_players(player_attributes)
    paths = tuple(
        path
        for path in sorted(input_dir.iterdir(), key=lambda value: value.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    gates = [
        resolve_participant_angle_gate(
            path.name,
            catalog=catalog,
            confirmed_left_handed_players=left_handed,
        )
        for path in paths
    ]
    unresolved_prefixes = Counter(
        path.name.split("_hand-shot", 1)[0].split("_keyframe", 1)[0]
        for path, gate in zip(paths, gates, strict=True)
        if gate.status == "unresolved"
    )
    return {
        "schemaVersion": 1,
        "artifactType": "hand_angle_participant_gate_audit",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": False,
        "inputDirectory": input_dir.resolve().as_posix(),
        "videoCatalog": {
            "path": video_catalog.resolve().as_posix(),
            "sha256": _sha256(video_catalog),
        },
        "playerAttributes": {
            "path": player_attributes.resolve().as_posix(),
            "sha256": _sha256(player_attributes),
            "confirmedLeftHandedPlayers": sorted(left_handed),
        },
        "counts": {
            "total": len(paths),
            "resolved": sum(gate.status == "resolved" for gate in gates),
            "unresolved": sum(gate.status == "unresolved" for gate in gates),
            "angleBPossible": sum(gate.angle_b_possible is True for gate in gates),
            "angleBExcluded": sum(gate.angle_b_possible is False for gate in gates),
        },
        "unresolvedPrefixes": dict(sorted(unresolved_prefixes.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--video-catalog", type=Path, required=True)
    parser.add_argument("--player-attributes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit_participant_gate(
        input_dir=args.input_dir.resolve(),
        video_catalog=args.video_catalog.resolve(),
        player_attributes=args.player_attributes.resolve(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["counts"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
