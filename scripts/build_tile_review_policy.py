from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mleague_haihu_creator.tile_review_policy import (
    ReviewedPrediction,
    candidate_quality_tier,
    derive_review_policy,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _manifest_by_candidate(root: Path) -> dict[str, dict[str, Any]]:
    return {
        record["candidateId"]: record
        for record in _read_jsonl(root / "manifest.jsonl")
    }


def build_policy(
    root: Path,
    review_directory: Path,
    output: Path,
    *,
    target_precision: float,
    minimum_selected: int,
    base_probability: float,
) -> dict[str, Any]:
    records = _manifest_by_candidate(root)
    classified_path = review_directory / "classified_ge070_after_review.jsonl"
    rejected_path = review_directory / "rejected_ge070_after_review.jsonl"
    classified = _read_jsonl(classified_path)
    rejected = _read_jsonl(rejected_path)

    reviewed: list[ReviewedPrediction] = []
    missing = []
    for value in classified + rejected:
        record = records.get(value["candidateId"])
        if record is None:
            missing.append(value["candidateId"])
            continue
        accepted_as_predicted = (
            value.get("disposition") == "classified"
            and value.get("actualTile") == value.get("predictedTile")
        )
        reviewed.append(
            ReviewedPrediction(
                predicted_tile=str(value["predictedTile"]),
                probability=float(value["maximumProbability"]),
                margin=float(value["margin"]),
                quality_tier=candidate_quality_tier(record),
                accepted_as_predicted=accepted_as_predicted,
            )
        )
    if missing:
        raise ValueError(
            f"{len(missing)} reviewed candidates are absent from manifest"
        )

    policy = derive_review_policy(
        reviewed,
        target_precision=target_precision,
        minimum_selected=minimum_selected,
        base_probability=base_probability,
    )
    policy["sourceDirectory"] = str(root)
    policy["reviewSources"] = [
        str(classified_path),
        str(rejected_path),
    ]
    policy["reviewedCounts"] = {
        "classified": len(classified),
        "rejected": len(rejected),
        "total": len(reviewed),
        "acceptedAsPredicted": sum(
            value.accepted_as_predicted for value in reviewed
        ),
    }
    output.write_text(
        json.dumps(policy, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--review-directory",
        type=Path,
        help="default: <root>/predicted_triage",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="default: <root>/tile_review_policy.json",
    )
    parser.add_argument("--target-precision", type=float, default=1.0)
    parser.add_argument("--minimum-selected", type=int, default=5)
    parser.add_argument("--base-probability", type=float, default=0.70)
    args = parser.parse_args()
    review_directory = (
        args.review_directory or args.root / "predicted_triage"
    )
    output = args.output or args.root / "tile_review_policy.json"
    policy = build_policy(
        args.root,
        review_directory,
        output,
        target_precision=args.target_precision,
        minimum_selected=args.minimum_selected,
        base_probability=args.base_probability,
    )
    enabled = sum(
        bool(rule["enabled"])
        for tier in policy["rules"].values()
        for rule in tier.values()
    )
    disabled = sum(
        not bool(rule["enabled"])
        for tier in policy["rules"].values()
        for rule in tier.values()
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "reviewedCounts": policy["reviewedCounts"],
                "enabledRules": enabled,
                "disabledRules": disabled,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
