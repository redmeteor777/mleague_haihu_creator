from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from mleague_haihu_creator.learned_tile_classifier import (
    _new_model,
    hog_colour_feature,
)
from mleague_haihu_creator.training_candidate_extraction import (
    TILE_CLASS_FOLDERS,
)


def load_labelled_samples(
    root: Path,
) -> tuple[list[Path], np.ndarray, np.ndarray, list[dict[str, object]]]:
    manifest = {
        Path(record["path"]).name: record
        for record in (
            json.loads(line)
            for line in (root / "manifest.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        )
    }
    paths: list[Path] = []
    labels: list[str] = []
    groups: list[str] = []
    records: list[dict[str, object]] = []
    for label in TILE_CLASS_FOLDERS:
        directory = root / "classified" / "full" / label
        for path in sorted(directory.glob("*")):
            if not path.is_file():
                continue
            record = manifest.get(path.name)
            if record is None:
                raise ValueError(f"labelled image is absent from manifest: {path}")
            paths.append(path)
            labels.append(label)
            groups.append(Path(str(record["sourceVideo"])).name)
            records.append(record)
    if not paths:
        raise ValueError("no labelled full-hand tiles found")
    return paths, np.asarray(labels), np.asarray(groups), records


def extract_feature(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return hog_colour_feature(rgb)


def evaluate(root: Path, output_dir: Path) -> dict[str, object]:
    paths, labels, groups, records = load_labelled_samples(root)
    features = np.stack([extract_feature(path) for path in paths])
    logo = LeaveOneGroupOut()
    predictions: list[dict[str, object]] = []
    folds: list[dict[str, object]] = []
    for fold_index, (train, test) in enumerate(
        logo.split(features, labels, groups), start=1
    ):
        classifier = _new_model()
        classifier.fit(features[train], labels[train])
        scores = classifier.predict_proba(features[test])
        order = np.argsort(scores, axis=1)[:, ::-1]
        classes = np.asarray(classifier[-1].classes_)
        top1 = classes[order[:, 0]]
        top3 = classes[order[:, : min(3, len(classes))]]
        ordered_scores = np.take_along_axis(
            scores,
            order[:, : min(3, len(classes))],
            axis=1,
        )
        seen = np.isin(labels[test], classes)
        top1_correct = top1 == labels[test]
        top3_correct = np.asarray(
            [truth in candidates for truth, candidates in zip(labels[test], top3)]
        )
        majority = Counter(labels[train]).most_common(1)[0][0]
        fold_group = str(groups[test][0])
        folds.append(
            {
                "fold": fold_index,
                "testVideo": fold_group,
                "trainSamples": int(len(train)),
                "testSamples": int(len(test)),
                "unseenClassSamples": int(np.sum(~seen)),
                "top1Accuracy": float(np.mean(top1_correct)),
                "top3Accuracy": float(np.mean(top3_correct)),
                "seenTop1Accuracy": (
                    float(np.mean(top1_correct[seen])) if np.any(seen) else None
                ),
                "seenTop3Accuracy": (
                    float(np.mean(top3_correct[seen])) if np.any(seen) else None
                ),
                "majorityBaselineAccuracy": float(
                    np.mean(labels[test] == majority)
                ),
            }
        )
        for local_index, sample_index in enumerate(test):
            record = records[int(sample_index)]
            predictions.append(
                {
                    "candidateId": record["candidateId"],
                    "sourceVideo": record["sourceVideo"],
                    "timestampSeconds": record["timestampSeconds"],
                    "groupId": record["groupId"],
                    "truth": str(labels[sample_index]),
                    "top1": str(top1[local_index]),
                    "top2": (
                        str(top3[local_index, 1])
                        if top3.shape[1] >= 2
                        else ""
                    ),
                    "top3": (
                        str(top3[local_index, 2])
                        if top3.shape[1] >= 3
                        else ""
                    ),
                    "top1Score": float(ordered_scores[local_index, 0]),
                    "top2Score": float(ordered_scores[local_index, 1]),
                    "decisionMargin": float(
                        ordered_scores[local_index, 0]
                        - ordered_scores[local_index, 1]
                    ),
                    "classSeenInTraining": bool(seen[local_index]),
                    "top1Correct": bool(top1_correct[local_index]),
                    "top3Correct": bool(top3_correct[local_index]),
                    "path": str(paths[sample_index]),
                }
            )
    truth = np.asarray([str(value["truth"]) for value in predictions])
    top1 = np.asarray([str(value["top1"]) for value in predictions])
    seen = np.asarray(
        [bool(value["classSeenInTraining"]) for value in predictions]
    )
    top3_correct = np.asarray(
        [bool(value["top3Correct"]) for value in predictions]
    )
    margins = np.asarray(
        [float(value["decisionMargin"]) for value in predictions]
    )
    correct = top1 == truth
    confidence_curve = []
    for percentile in (0, 25, 50, 60, 70, 75, 80, 85, 90, 92, 94, 95, 96, 97, 98, 99):
        threshold = float(np.percentile(margins, percentile))
        selected = margins >= threshold
        by_video = []
        for video in sorted(set(groups)):
            video_mask = np.asarray(
                [
                    Path(str(value["sourceVideo"])).name == video
                    for value in predictions
                ]
            )
            chosen = selected & video_mask
            by_video.append(
                {
                    "video": video,
                    "samples": int(np.sum(chosen)),
                    "precision": (
                        float(np.mean(correct[chosen]))
                        if np.any(chosen)
                        else None
                    ),
                }
            )
        confidence_curve.append(
            {
                "percentile": percentile,
                "minimumDecisionMargin": threshold,
                "samples": int(np.sum(selected)),
                "coverage": float(np.mean(selected)),
                "precision": float(np.mean(correct[selected])),
                "perVideo": by_video,
            }
        )
    per_class = []
    for label in TILE_CLASS_FOLDERS:
        mask = truth == label
        if not np.any(mask):
            continue
        per_class.append(
            {
                "label": label,
                "support": int(np.sum(mask)),
                "videos": int(
                    len(
                        {
                            Path(str(value["sourceVideo"])).name
                            for value in predictions
                            if value["truth"] == label
                        }
                    )
                ),
                "top1Accuracy": float(np.mean(top1[mask] == truth[mask])),
                "top3Accuracy": float(np.mean(top3_correct[mask])),
                "unseenClassSamples": int(np.sum(~seen[mask])),
            }
        )
    report: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "group_held_out_hand_tile_classification_evaluation",
        "datasetRoot": str(root),
        "classifier": {
            "type": "StandardScaler_HOG_COLOUR_RBF_SVM_probability",
            "C": 6.0,
            "classWeight": "balanced",
            "productionModelFactoryShared": True,
        },
        "split": {
            "type": "leave_one_video_out",
            "folds": len(folds),
            "leakageGuard": "all samples from the held-out video are excluded from training",
        },
        "dataset": {
            "samples": len(paths),
            "classes": len(set(labels)),
            "videos": len(set(groups)),
            "sceneGroups": len({str(value["groupId"]) for value in records}),
            "ignoredUnknownClassDirectories": ["next"],
            "partialSamplesUsed": 0,
        },
        "metrics": {
            "top1Accuracy": float(np.mean(top1 == truth)),
            "top3Accuracy": float(np.mean(top3_correct)),
            "seenClassSamples": int(np.sum(seen)),
            "unseenClassSamples": int(np.sum(~seen)),
            "seenTop1Accuracy": float(np.mean(top1[seen] == truth[seen])),
            "seenTop3Accuracy": float(np.mean(top3_correct[seen])),
            "balancedAccuracy": float(balanced_accuracy_score(truth, top1)),
            "macroF1": float(f1_score(truth, top1, average="macro")),
            "majorityBaselineAccuracy": float(
                np.average(
                    [value["majorityBaselineAccuracy"] for value in folds],
                    weights=[value["testSamples"] for value in folds],
                )
            ),
        },
        "folds": folds,
        "perClass": per_class,
        "confidenceCurve": confidence_curve,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.dataset_root, args.output_dir)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
