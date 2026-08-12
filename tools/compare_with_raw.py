from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote


def decode_round(round_value: dict[str, Any]) -> list[Any]:
    payload = json.loads(unquote(round_value["payload"]))
    return payload["log"][0]


def count_reference_content(raw: dict[str, Any]) -> dict[str, Any]:
    initial_tiles = 0
    draws_and_calls = 0
    discards_and_declarations = 0
    calls = 0
    declarations = 0
    agari = 0
    ryukyoku = 0
    for round_value in raw["rounds"]:
        log = decode_round(round_value)
        for base in (4, 7, 10, 13):
            initial_tiles += len(log[base])
            draws_and_calls += len(log[base + 1])
            discards_and_declarations += len(log[base + 2])
            calls += sum(isinstance(value, str) for value in log[base + 1])
            declarations += sum(isinstance(value, str) for value in log[base + 2])
        if log[16][0] == "和了":
            agari += 1
        elif log[16][0] == "流局":
            ryukyoku += 1
    return {
        "initialTiles": initial_tiles,
        "drawsAndCalls": draws_and_calls,
        "discardsAndDeclarations": discards_and_declarations,
        "calls": calls,
        "declarations": declarations,
        "agariRounds": agari,
        "ryukyokuRounds": ryukyoku,
    }


def compare(
    baseline: dict[str, Any], reviewed: dict[str, Any], raw: dict[str, Any]
) -> dict[str, Any]:
    baseline_players = [value["name"] for value in baseline["players"]]
    raw_players = [value["name"] for value in raw["players"]]
    baseline_round_ids = [value["roundId"] for value in baseline["rounds"]]
    reviewed_round_ids = [value["roundId"] for value in reviewed["rounds"]]
    raw_round_ids = [value["roundId"] for value in raw["rounds"]]
    return {
        "schemaVersion": 1,
        "artifactType": "video_vs_reference_raw_comparison",
        "referenceGameId": raw["gameId"],
        "identity": {
            "dateMatch": baseline["date"] == raw["date"],
            "playerOrderMatch": baseline_players == raw_players,
            "matchedPlayers": sum(
                left == right
                for left, right in zip(baseline_players, raw_players, strict=True)
            ),
        },
        "coarseRoundScan": {
            "detected": len(baseline_round_ids),
            "reference": len(raw_round_ids),
            "exactMatches": len(set(baseline_round_ids) & set(raw_round_ids)),
            "missed": [value for value in raw_round_ids if value not in baseline_round_ids],
        },
        "reviewedRoundScan": {
            "detected": len(reviewed_round_ids),
            "reference": len(raw_round_ids),
            "orderMatch": reviewed_round_ids == raw_round_ids,
            "missed": [value for value in raw_round_ids if value not in reviewed_round_ids],
            "extra": [value for value in reviewed_round_ids if value not in raw_round_ids],
        },
        "tileLevel": {
            "videoOnlyRawEligibleRounds": baseline["summary"]["rawEligibleRoundCount"],
            "referenceContent": count_reference_content(raw),
            "status": "not_comparable",
            "reason": "tile recognizer/state reconstructor is not implemented; reference raw was opened only after the video-only baseline was frozen",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--reviewed-rounds", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    reviewed = json.loads(args.reviewed_rounds.read_text(encoding="utf-8"))
    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    result = compare(baseline, reviewed, raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
