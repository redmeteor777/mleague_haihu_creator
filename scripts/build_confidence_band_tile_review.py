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
)


def build_confidence_band_queue(
    root: Path,
    output: Path,
    *,
    lower: float,
    split: float,
    upper: float,
) -> dict[str, Any]:
    if not 0.0 <= lower < split < upper <= 1.0:
        raise ValueError("thresholds must satisfy 0 <= lower < split < upper <= 1")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")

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
    unclassified_features = np.asarray(
        [extract_feature(path) for path in unclassified]
    )
    probabilities = model.predict_proba(unclassified_features)
    classes = model[-1].classes_
    order = np.argsort(probabilities, axis=1)[:, ::-1]

    lower_name = f"gt{int(lower * 100):03d}_le{int(split * 100):03d}"
    upper_name = f"gt{int(split * 100):03d}_le{int(upper * 100):03d}"
    predictions = []
    band_counts = {lower_name: 0, upper_name: 0}
    for index, source in enumerate(unclassified):
        top_index = order[index, 0]
        second_index = order[index, 1]
        probability = float(probabilities[index, top_index])
        if not lower < probability <= upper:
            continue
        band = lower_name if probability <= split else upper_name
        record = records.get(source.name)
        if record is None:
            raise ValueError(f"unclassified image is absent from manifest: {source}")
        relative = Path(band) / source.name
        predictions.append(
            {
                "candidateId": record["candidateId"],
                "predictedTile": str(classes[top_index]),
                "maximumProbability": probability,
                "margin": probability
                - float(probabilities[index, second_index]),
                "confidenceBand": band,
                "originalPath": str(source.relative_to(root)).replace("\\", "/"),
                "reviewPath": str(relative).replace("\\", "/"),
                "sourceVideo": record["sourceVideo"],
                "timestampSeconds": record["timestampSeconds"],
                "groupId": record["groupId"],
                "automaticallyRejected": False,
                "manualReviewRequired": True,
            }
        )
        band_counts[band] += 1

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
    summary = {
        "schemaVersion": 1,
        "artifactType": "confidence_band_tile_review_queue",
        "sourceDirectory": str(root),
        "outputDirectory": str(output),
        "classifier": {
            "kind": "hog_colour_rbf_svm",
            "labelledSamples": len(labelled),
            "classes": len(set(labels)),
        },
        "selectionPolicy": {
            "lowerExclusive": lower,
            "splitInclusive": split,
            "upperInclusive": upper,
            "automaticallyRejected": False,
            "manualReviewRequired": True,
            "movedFromUnclassified": True,
        },
        "counts": {
            "unclassifiedInput": len(unclassified),
            "reviewCandidates": len(predictions),
            "byBand": band_counts,
            "unclassifiedRemaining": remaining,
        },
        "manifest": "predictions.jsonl",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        f"""# 確信度帯別・レビュー待ち

同一モデルのTop-1確率を使い、次の2帯域へ分けている。

- `{lower_name}`: {lower:.0%}超～{split:.0%}以下
- `{upper_name}`: {split:.0%}超～{upper:.0%}以下

画像は`unclassified`から移動済み。自動rejectではない。
""",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lower", type=float, default=0.10)
    parser.add_argument("--split", type=float, default=0.20)
    parser.add_argument("--upper", type=float, default=0.30)
    args = parser.parse_args()
    summary = build_confidence_band_queue(
        args.root,
        args.output,
        lower=args.lower,
        split=args.split,
        upper=args.upper,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
