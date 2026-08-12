from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from mleague_haihu_creator.evaluation import (
    maximum_candidate_matching,
    multiset_overlap,
)


def decode_round(round_value: dict[str, Any]) -> list[Any]:
    return json.loads(unquote(round_value["payload"]))["log"][0]


def counter_dict(values: list[int]) -> dict[str, int]:
    return {str(code): count for code, count in sorted(Counter(values).items())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--round-index", type=int, default=0)
    parser.add_argument("--player-slot", type=int, default=0)
    parser.add_argument("--predictions", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    round_value = raw["rounds"][args.round_index]
    log = decode_round(round_value)
    base = 4 + args.player_slot * 3
    expected = [int(value) for value in log[base]]
    evaluations = []
    for path in args.predictions:
        prediction = json.loads(path.read_text(encoding="utf-8"))
        choices = [
            [int(value["tileCode"]) for value in tile["candidates"]]
            for tile in prediction["tiles"]
        ]
        top1 = [value[0] for value in choices]
        evaluations.append(
            {
                "classifier": prediction["classifier"],
                "predictionArtifact": str(path.resolve()),
                "top1MultisetMatches": multiset_overlap(top1, expected),
                "top1ExactMultiset": Counter(top1) == Counter(expected),
                "top1Missing": counter_dict(list((Counter(expected) - Counter(top1)).elements())),
                "top1Extra": counter_dict(list((Counter(top1) - Counter(expected)).elements())),
                "top3MaximumMatching": maximum_candidate_matching(choices, expected),
                "tileCount": len(expected),
            }
        )

    result = {
        "schemaVersion": 1,
        "artifactType": "reference_raw_assisted_opening_evaluation",
        "productionInputEligible": False,
        "referenceGameId": raw["gameId"],
        "roundId": round_value["roundId"],
        "playerSlot": args.player_slot,
        "playerName": raw["players"][args.player_slot]["name"],
        "reference": {
            "initialTiles": expected,
            "firstDraw": log[base + 1][0],
            "firstDiscard": log[base + 2][0],
        },
        "orderIndependentEvaluations": evaluations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
