from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PLAYERS = [
    {"name": "石井一馬", "team": "EARTH JETS", "seat": 0},
    {"name": "下石戟", "team": "BEAST X", "seat": 1},
    {"name": "園田賢", "team": "赤坂ドリブンズ", "seat": 2},
    {"name": "鈴木優", "team": "U-NEXT Pirates", "seat": 3},
]


def build_baseline(identity: dict[str, Any], scenes: dict[str, Any]) -> dict[str, Any]:
    rounds = []
    for transition in scenes["roundTransitions"]:
        rounds.append(
            {
                "roundId": transition.get(
                    "expectedRoundId",
                    f'{transition["expectedRoundBaseId"]}-0',
                ),
                "round": (
                    f'{transition["expectedRound"]}'
                    f'{transition.get("expectedHonba", 0)}本場'
                ),
                "candidateStartSeconds": transition["candidateStartSeconds"],
                "verification": {
                    "status": "inferred",
                    "reason": transition["reason"],
                },
                "rawPayload": None,
                "rawStatus": "needs_review",
                "missing": [
                    "honba/kyotaku OCR confirmation",
                    "dora indicators",
                    "initial hands",
                    "draw/discard/call sequences",
                    "round result and score delta",
                ],
            }
        )

    return {
        "schemaVersion": 1,
        "artifactType": "video_only_baseline",
        "gameId": identity["gameId"],
        "date": identity["date"],
        "players": PLAYERS,
        "initialScores": [25000, 25000, 25000, 25000],
        "rounds": rounds,
        "summary": {
            "detectedRoundCount": len(rounds),
            "rawEligibleRoundCount": 0,
            "status": "needs_review",
            "note": "Created before opening the reference raw; null payloads are not compatible raw output.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--identity", required=True, type=Path)
    parser.add_argument("--scenes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    identity = json.loads(args.identity.read_text(encoding="utf-8"))
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))
    payload = build_baseline(identity, scenes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
