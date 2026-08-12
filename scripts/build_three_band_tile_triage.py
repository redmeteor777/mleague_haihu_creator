from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from build_high_confidence_tile_review import (
    _load_labelled,
    _new_model,
    _read_manifest,
    extract_feature,
    prepare_review_output,
)
from exclude_near_duplicate_review_candidates import exclude_near_duplicates
from mleague_haihu_creator.tile_review_policy import (
    candidate_quality_tier,
    high_confidence_eligible,
)


def build_three_band_triage(
    root: Path,
    output: Path,
    *,
    low_upper: float,
    high_lower: float,
    prediction_batch_size: int = 256,
    review_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not 0.0 < low_upper < high_lower < 1.0:
        raise ValueError(
            "thresholds must satisfy 0 < low_upper < high_lower < 1"
        )
    if prediction_batch_size < 1:
        raise ValueError("prediction_batch_size must be positive")
    prepare_review_output(output)

    records = _read_manifest(root)
    labelled = _load_labelled(root, records)
    labelled_features = np.asarray(
        [extract_feature(value.path) for value in labelled]
    )
    labels = np.asarray([value.label for value in labelled])
    model = _new_model()
    model.fit(labelled_features, labels)

    unclassified = sorted(
        path
        for path in (root / "unclassified").iterdir()
        if path.is_file()
    )
    classes = model[-1].classes_

    predictions = []
    counts = {
        "lt030": 0,
        "ge070": 0,
        "leftUnclassified": 0,
        "heldByReviewPolicy": 0,
    }
    for batch_start in range(0, len(unclassified), prediction_batch_size):
        batch = unclassified[
            batch_start : batch_start + prediction_batch_size
        ]
        batch_features = np.asarray(
            [extract_feature(path) for path in batch]
        )
        probabilities = model.predict_proba(batch_features)
        order = np.argsort(probabilities, axis=1)[:, ::-1]
        for index, source in enumerate(batch):
            top_index = order[index, 0]
            second_index = order[index, 1]
            probability = float(probabilities[index, top_index])
            predicted = str(classes[top_index])
            margin = probability - float(
                probabilities[index, second_index]
            )
            record = records.get(source.name)
            if record is None:
                raise ValueError(
                    f"unclassified image is absent from manifest: {source}"
                )
            quality_tier = candidate_quality_tier(record)
            policy_eligible = False
            policy_reason = "not_high_band"
            required_probability = high_lower
            if probability < low_upper:
                band = "lt030"
                relative = Path(band) / source.name
            elif probability >= high_lower:
                (
                    policy_eligible,
                    policy_reason,
                    required_probability,
                ) = high_confidence_eligible(
                    review_policy,
                    quality_tier=quality_tier,
                    predicted_tile=predicted,
                    probability=probability,
                    margin=margin,
                    fallback_probability=high_lower,
                )
                if not policy_eligible:
                    counts["leftUnclassified"] += 1
                    counts["heldByReviewPolicy"] += 1
                    continue
                band = "ge070"
                relative = Path(band) / predicted / source.name
            else:
                counts["leftUnclassified"] += 1
                continue

            predictions.append(
                {
                    "candidateId": record["candidateId"],
                    "predictedTile": predicted,
                    "maximumProbability": probability,
                    "margin": margin,
                    "qualityTier": quality_tier,
                    "reviewPolicyReason": policy_reason,
                    "requiredProbability": required_probability,
                    "confidenceBand": band,
                    "originalPath": str(source.relative_to(root)).replace(
                        "\\", "/"
                    ),
                    "reviewPath": str(relative).replace("\\", "/"),
                    "sourceVideo": record["sourceVideo"],
                    "timestampSeconds": record["timestampSeconds"],
                    "groupId": record["groupId"],
                    "automaticallyConfirmed": False,
                    "manualReviewRequired": True,
                }
            )
            counts[band] += 1

    current_unclassified = {
        path.name
        for path in (root / "unclassified").iterdir()
        if path.is_file()
    }
    initial_unclassified = {path.name for path in unclassified}
    if current_unclassified != initial_unclassified:
        raise RuntimeError("unclassified changed during inference; nothing was moved")

    missing = [
        root / prediction["originalPath"]
        for prediction in predictions
        if not (root / prediction["originalPath"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} selected source files disappeared during inference"
        )

    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.jsonl").open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        for prediction in predictions:
            handle.write(
                json.dumps(
                    prediction,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    for prediction in predictions:
        source = root / prediction["originalPath"]
        target = output / prediction["reviewPath"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(source, target)

    remaining = sum(
        1 for path in (root / "unclassified").iterdir() if path.is_file()
    )
    if remaining != counts["leftUnclassified"]:
        raise RuntimeError(
            f"unexpected unclassified count: {remaining} "
            f"!= {counts['leftUnclassified']}"
        )
    summary = {
        "schemaVersion": 1,
        "artifactType": "three_band_tile_review_queue",
        "sourceDirectory": str(root),
        "outputDirectory": str(output),
        "classifier": {
            "kind": "hog_colour_rbf_svm",
            "labelledSamples": len(labelled),
            "classes": len(set(labels)),
            "predictionBatchSize": prediction_batch_size,
            "classTierReviewPolicyApplied": review_policy is not None,
        },
        "selectionPolicy": {
            "low": f"p < {low_upper}",
            "high": f"p >= {high_lower}",
            "middleLeftUnclassified": (
                f"{low_upper} <= p < {high_lower}"
            ),
            "movedFromUnclassified": True,
            "automaticallyConfirmed": False,
            "manualReviewRequired": True,
            "reviewPolicy": (
                "class and extraction-tier specific"
                if review_policy is not None
                else None
            ),
        },
        "counts": {
            "unclassifiedInput": len(unclassified),
            **counts,
            "movedTotal": len(predictions),
            "unclassifiedRemaining": remaining,
        },
        "manifest": "predictions.jsonl",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        """# 牌画像レビュー待ち

- `lt030`: Top-1確率30%未満。単一フォルダ。
- `ge070/{牌種}`: 70%以上。予測牌種別フォルダ。
- 30%以上70%未満は`unclassified`に残す。
- 既存教師画像との近似重複は`reject/near_duplicate`へ自動除外する。

すべて自動確定前のレビュー対象である。
""",
        encoding="utf-8",
    )
    exclude_near_duplicates(root, output)
    return json.loads(
        (output / "summary.json").read_text(encoding="utf-8")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="review queue directory (default: <root>/predicted_triage)",
    )
    parser.add_argument("--low-upper", type=float, default=0.30)
    parser.add_argument("--high-lower", type=float, default=0.70)
    parser.add_argument("--prediction-batch-size", type=int, default=256)
    parser.add_argument(
        "--review-policy",
        type=Path,
        help=(
            "class/tier policy JSON "
            "(default: <root>/tile_review_policy.json when present)"
        ),
    )
    args = parser.parse_args()
    output = args.output or args.root / "predicted_triage"
    policy_path = args.review_policy
    if policy_path is None:
        candidate = args.root / "tile_review_policy.json"
        policy_path = candidate if candidate.is_file() else None
    review_policy = (
        json.loads(policy_path.read_text(encoding="utf-8"))
        if policy_path is not None
        else None
    )
    summary = build_three_band_triage(
        args.root,
        output,
        low_upper=args.low_upper,
        high_lower=args.high_lower,
        prediction_batch_size=args.prediction_batch_size,
        review_policy=review_policy,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
