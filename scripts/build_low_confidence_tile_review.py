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


def build_low_confidence_queue(
    root: Path,
    output: Path,
    *,
    maximum_probability: float,
) -> dict[str, Any]:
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

    predictions = []
    for index, source in enumerate(unclassified):
        top_index = order[index, 0]
        second_index = order[index, 1]
        probability = float(probabilities[index, top_index])
        if probability > maximum_probability:
            continue
        record = records.get(source.name)
        if record is None:
            raise ValueError(f"unclassified image is absent from manifest: {source}")
        predictions.append(
            {
                "candidateId": record["candidateId"],
                "predictedTile": str(classes[top_index]),
                "maximumProbability": probability,
                "margin": probability
                - float(probabilities[index, second_index]),
                "originalPath": str(source.relative_to(root)).replace("\\", "/"),
                "reviewPath": source.name,
                "sourceVideo": record["sourceVideo"],
                "timestampSeconds": record["timestampSeconds"],
                "groupId": record["groupId"],
                "automaticallyRejected": False,
                "manualReviewRequired": True,
            }
        )

    # Do not partially move a queue if unclassified changed during inference.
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
        shutil.move(source, target)

    remaining = sum(
        1 for path in (root / "unclassified").iterdir() if path.is_file()
    )
    summary = {
        "schemaVersion": 1,
        "artifactType": "low_confidence_tile_review_queue",
        "sourceDirectory": str(root),
        "outputDirectory": str(output),
        "classifier": {
            "kind": "hog_colour_rbf_svm",
            "labelledSamples": len(labelled),
            "classes": len(set(labels)),
        },
        "selectionPolicy": {
            "maximumTop1Probability": maximum_probability,
            "purpose": "likely_reject_manual_review",
            "automaticallyRejected": False,
            "manualReviewRequired": True,
            "movedFromUnclassified": True,
            "singleImageDirectory": True,
        },
        "counts": {
            "unclassifiedInput": len(unclassified),
            "lowConfidenceReviewCandidates": len(predictions),
            "unclassifiedRemaining": remaining,
        },
        "manifest": "predictions.jsonl",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        """# 低確信牌画像・レビュー待ち

最大Top-1確率が指定値以下の画像を、`unclassified`からこの単一
フォルダへ移動している。自動rejectではない。

- ゴミ、見切れ、複数牌、少数クラスの良質画像が混在し得る。
- 人が確認して`reject`または`classified/full/{牌種}`へ移動する。
- 詳細は`predictions.jsonl`と`summary.json`を参照する。
""",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-probability", type=float, default=0.10)
    args = parser.parse_args()
    summary = build_low_confidence_queue(
        args.root,
        args.output,
        maximum_probability=args.maximum_probability,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
