from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.svm import SVC

from mleague_haihu_creator.tile_classifier import _normalized_face_rgb
from mleague_haihu_creator.training_candidate_extraction import TILE_CLASS_FOLDERS


def _manifest_by_name(root: Path) -> dict[str, dict[str, object]]:
    return {
        Path(record["path"]).name: record
        for record in (
            json.loads(line)
            for line in (root / "manifest.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        )
    }


def load_samples(
    root: Path,
) -> tuple[list[Path], np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    manifest = _manifest_by_name(root)
    paths: list[Path] = []
    tile_labels: list[str] = []
    accepted: list[bool] = []
    groups: list[str] = []
    records: list[dict[str, object]] = []

    def add(path: Path, label: str, is_accepted: bool) -> None:
        record = manifest.get(path.name)
        if record is None:
            raise ValueError(f"image is absent from manifest: {path}")
        paths.append(path)
        tile_labels.append(label)
        accepted.append(is_accepted)
        groups.append(Path(str(record["sourceVideo"])).name)
        records.append(record)

    for label in TILE_CLASS_FOLDERS:
        for path in sorted((root / "classified" / "full" / label).glob("*")):
            if path.is_file():
                add(path, label, True)
    for path in sorted((root / "reject").glob("*")):
        if path.is_file():
            add(path, "", False)
    if not paths:
        raise ValueError("no classified/full or reject samples found")
    return (
        paths,
        np.asarray(tile_labels),
        np.asarray(accepted),
        np.asarray(groups),
        records,
    )


def extract_embeddings(
    paths: list[Path], cache_path: Path, batch_size: int
) -> np.ndarray:
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    cache_key = [
        (str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
        for path in paths
    ]
    if cache_path.exists():
        cache = np.load(cache_path, allow_pickle=True)
        if cache["cache_key"].tolist() == [list(value) for value in cache_key]:
            return np.asarray(cache["embeddings"], dtype=np.float32)

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    transform = weights.transforms()
    embeddings: list[np.ndarray] = []
    for start in range(0, len(paths), batch_size):
        tensors = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            face = _normalized_face_rgb(rgb)
            tensors.append(transform(Image.fromarray(face)))
        batch = torch.stack(tensors).to(device)
        with torch.inference_mode():
            vectors = torch.nn.functional.normalize(model(batch), dim=1)
        embeddings.append(vectors.cpu().numpy().astype(np.float32))
        print(f"embedded {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    result = np.concatenate(embeddings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        cache_key=np.asarray(cache_key, dtype=object),
        embeddings=result,
    )
    return result


def _tile_predictions(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    classifier = SVC(
        C=10.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        decision_function_shape="ovr",
    )
    classifier.fit(train_x, train_y)
    scores = classifier.decision_function(test_x)
    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)
    order = np.argsort(scores, axis=1)[:, ::-1]
    classes = np.asarray(classifier.classes_)
    svm_top1 = classes[order[:, 0]]
    margin = (
        np.take_along_axis(scores, order[:, :1], axis=1)[:, 0]
        - np.take_along_axis(scores, order[:, 1:2], axis=1)[:, 0]
    )

    centroids = []
    for label in classes:
        centroid = np.mean(train_x[train_y == label], axis=0)
        centroids.append(centroid / max(np.linalg.norm(centroid), 1e-8))
    centroid_top1 = classes[
        np.argmax(test_x @ np.stack(centroids).T, axis=1)
    ]
    nearest_top1 = train_y[np.argmax(test_x @ train_x.T, axis=1)]
    return svm_top1, centroid_top1, nearest_top1, margin


def evaluate(
    root: Path,
    output_dir: Path,
    batch_size: int,
    split_type: str,
) -> dict[str, object]:
    paths, labels, accepted, groups, records = load_samples(root)
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings = extract_embeddings(
        paths, output_dir / "resnet18_embeddings.npz", batch_size
    )
    perceptual_hashes = np.asarray(
        [int(str(record["perceptualHash"]), 16) for record in records],
        dtype=np.uint64,
    )
    popcount = np.asarray(
        [int(value).bit_count() for value in range(256)], dtype=np.uint8
    )
    rows: list[dict[str, object]] = []
    if split_type == "video":
        evaluation_groups = groups
        splitter = LeaveOneGroupOut()
        splits = list(
            splitter.split(embeddings, accepted, evaluation_groups)
        )
        leakage_guard = (
            "all accepted and rejected samples from the held-out video "
            "are excluded from training"
        )
    else:
        evaluation_groups = np.asarray(
            [
                (
                    f"{record['sourceVideoKey']}_"
                    f"b{int(float(record['timestampSeconds']) // 120):04d}"
                )
                for record in records
            ]
        )
        splitter = StratifiedGroupKFold(
            n_splits=10, shuffle=True, random_state=20260729
        )
        splits = list(
            splitter.split(embeddings, accepted, evaluation_groups)
        )
        leakage_guard = (
            "all samples from the same source-video 120-second block are "
            "kept in one fold; nearby frames cannot cross train/test"
        )
    for fold, (train, test) in enumerate(splits, start=1):
        quality = SVC(
            C=10.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
        )
        quality.fit(embeddings[train], accepted[train])
        quality_score = quality.decision_function(embeddings[test])
        joint_labels = np.where(accepted[train], labels[train], "__reject__")
        joint = SVC(
            C=10.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            decision_function_shape="ovr",
        )
        joint.fit(embeddings[train], joint_labels)
        joint_scores = joint.decision_function(embeddings[test])
        joint_order = np.argsort(joint_scores, axis=1)[:, ::-1]
        joint_top1 = np.asarray(joint.classes_)[joint_order[:, 0]]
        joint_margin = (
            np.take_along_axis(
                joint_scores, joint_order[:, :1], axis=1
            )[:, 0]
            - np.take_along_axis(
                joint_scores, joint_order[:, 1:2], axis=1
            )[:, 0]
        )
        quality_similarities = embeddings[test] @ embeddings[train].T
        neighbour_order = np.argsort(
            quality_similarities, axis=1
        )[:, ::-1]
        neighbour_k = min(15, len(train))
        neighbour_purity = np.mean(
            accepted[train][neighbour_order[:, :neighbour_k]], axis=1
        )
        nearest_accepted_similarity = np.max(
            quality_similarities[:, accepted[train]], axis=1
        )
        nearest_rejected_similarity = np.max(
            quality_similarities[:, ~accepted[train]], axis=1
        )
        neighbour_similarity_gap = (
            nearest_accepted_similarity - nearest_rejected_similarity
        )
        xor = np.bitwise_xor(
            perceptual_hashes[test, None], perceptual_hashes[train][None, :]
        )
        hamming = popcount[
            xor.view(np.uint8).reshape(len(test), len(train), 8)
        ].sum(axis=2)
        accepted_train_mask = accepted[train]
        accepted_hamming = hamming[:, accepted_train_mask]
        rejected_hamming = hamming[:, ~accepted_train_mask]
        nearest_accepted_hamming_index = np.argmin(
            accepted_hamming, axis=1
        )
        nearest_accepted_hamming = np.min(accepted_hamming, axis=1)
        nearest_rejected_hamming = np.min(rejected_hamming, axis=1)
        phash_top1 = labels[train[accepted_train_mask]][
            nearest_accepted_hamming_index
        ]

        accepted_train = train[accepted[train]]
        svm, centroid, nearest, margin = _tile_predictions(
            embeddings[accepted_train],
            labels[accepted_train],
            embeddings[test],
        )
        counts = Counter(labels[accepted_train])
        video_counts: dict[str, int] = {}
        for label in set(labels[accepted_train]):
            video_counts[label] = len(
                set(groups[accepted_train][labels[accepted_train] == label])
            )
        for local, index in enumerate(test):
            rows.append(
                {
                    "candidateId": records[int(index)]["candidateId"],
                    "sourceVideo": records[int(index)]["sourceVideo"],
                    "fold": fold,
                    "truthAccepted": bool(accepted[index]),
                    "truthTile": str(labels[index]),
                    "qualityScore": float(quality_score[local]),
                    "qualityPredictedAccepted": bool(quality_score[local] >= 0),
                    "jointTop1": str(joint_top1[local]),
                    "jointDecisionMargin": float(joint_margin[local]),
                    "qualityNeighbourPurity15": float(
                        neighbour_purity[local]
                    ),
                    "qualityNearestAcceptedSimilarity": float(
                        nearest_accepted_similarity[local]
                    ),
                    "qualityNearestRejectedSimilarity": float(
                        nearest_rejected_similarity[local]
                    ),
                    "qualityNeighbourSimilarityGap": float(
                        neighbour_similarity_gap[local]
                    ),
                    "nearestAcceptedPerceptualHamming": int(
                        nearest_accepted_hamming[local]
                    ),
                    "nearestRejectedPerceptualHamming": int(
                        nearest_rejected_hamming[local]
                    ),
                    "perceptualHashTop1": str(phash_top1[local]),
                    "svmTop1": str(svm[local]),
                    "centroidTop1": str(centroid[local]),
                    "nearestTop1": str(nearest[local]),
                    "tileDecisionMargin": float(margin[local]),
                    "threeWayAgreement": bool(
                        svm[local] == centroid[local] == nearest[local]
                    ),
                    "fourWayAgreement": bool(
                        svm[local]
                        == centroid[local]
                        == nearest[local]
                        == phash_top1[local]
                    ),
                    "trainingClassSamples": int(counts[str(svm[local])]),
                    "trainingClassVideos": int(video_counts[str(svm[local])]),
                    "tileCorrect": bool(
                        accepted[index] and svm[local] == labels[index]
                    ),
                    "path": str(paths[index]),
                }
            )
        print(
            f"evaluated fold {fold}/{len(splits)}",
            flush=True,
        )

    quality_truth = np.asarray([bool(row["truthAccepted"]) for row in rows])
    quality_pred = np.asarray(
        [bool(row["qualityPredictedAccepted"]) for row in rows]
    )
    tile_correct = np.asarray([bool(row["tileCorrect"]) for row in rows])
    quality_scores = np.asarray([float(row["qualityScore"]) for row in rows])
    quality_purity = np.asarray(
        [float(row["qualityNeighbourPurity15"]) for row in rows]
    )
    quality_gap = np.asarray(
        [float(row["qualityNeighbourSimilarityGap"]) for row in rows]
    )
    tile_margins = np.asarray(
        [float(row["tileDecisionMargin"]) for row in rows]
    )
    agreement = np.asarray([bool(row["threeWayAgreement"]) for row in rows])
    four_way_agreement = np.asarray(
        [bool(row["fourWayAgreement"]) for row in rows]
    )
    accepted_hamming = np.asarray(
        [int(row["nearestAcceptedPerceptualHamming"]) for row in rows]
    )
    rejected_hamming = np.asarray(
        [int(row["nearestRejectedPerceptualHamming"]) for row in rows]
    )
    joint_agreement = np.asarray(
        [str(row["jointTop1"]) == str(row["svmTop1"]) for row in rows]
    )
    joint_margin = np.asarray(
        [float(row["jointDecisionMargin"]) for row in rows]
    )
    supported = np.asarray(
        [
            int(row["trainingClassSamples"]) >= 20
            and int(row["trainingClassVideos"]) >= 3
            for row in rows
        ]
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        quality_truth, quality_pred, average="binary", zero_division=0
    )

    rules: list[dict[str, object]] = []
    for quality_min in (0.0, 0.5, 1.0):
        for purity_min in (0.8, 0.9, 0.95, 1.0):
            for gap_min in (0.0, 0.02, 0.05, 0.1):
                selected = (
                    (quality_scores >= quality_min)
                    & (quality_purity >= purity_min)
                    & (quality_gap >= gap_min)
                    & agreement
                    & supported
                )
                _append_rule(
                    rules,
                    rows,
                    groups,
                    selected,
                    tile_correct,
                    quality_truth,
                    quality_min=quality_min,
                    purity_min=purity_min,
                    gap_min=gap_min,
                )
    for hamming_max in (0, 1, 2, 3, 4, 6, 8, 10):
        for reject_advantage in (0, 1, 2, 4):
            selected = (
                (accepted_hamming <= hamming_max)
                & (
                    accepted_hamming + reject_advantage
                    < rejected_hamming
                )
                & four_way_agreement
                & supported
            )
            _append_rule(
                rules,
                rows,
                groups,
                selected,
                tile_correct,
                quality_truth,
                perceptual_hamming_max=hamming_max,
                reject_hamming_advantage=reject_advantage,
            )
    for joint_margin_min in (0.0, 0.1, 0.2, 0.5, 0.8, 1.0):
        for quality_min in (0.0, 0.5, 1.0):
            selected = (
                joint_agreement
                & (joint_margin >= joint_margin_min)
                & (quality_scores >= quality_min)
                & agreement
                & supported
            )
            _append_rule(
                rules,
                rows,
                groups,
                selected,
                tile_correct,
                quality_truth,
                quality_min=quality_min,
                joint_margin_min=joint_margin_min,
            )
    rules.sort(
        key=lambda row: (
            float(row["endToEndPrecision"]),
            float(row["minimumPerVideoPrecisionWithAtLeast5Selections"]),
            int(row["samples"]),
        ),
        reverse=True,
    )
    report = {
        "schemaVersion": 1,
        "artifactType": "group_held_out_resnet_tile_classification_evaluation",
        "datasetRoot": str(root),
        "split": {
            "type": (
                "leave_one_video_out"
                if split_type == "video"
                else "stratified_120_second_block_10_fold"
            ),
            "videos": len(set(groups)),
            "evaluationGroups": len(set(evaluation_groups)),
            "leakageGuard": leakage_guard,
        },
        "dataset": {
            "reviewedSamples": len(paths),
            "acceptedTileSamples": int(np.sum(accepted)),
            "rejectedSamples": int(np.sum(~accepted)),
            "tileClasses": len(set(labels[accepted])),
        },
        "qualityGate": {
            "precisionAtZero": float(precision),
            "recallAtZero": float(recall),
            "f1AtZero": float(f1),
        },
        "tileClassifier": {
            "acceptedTop1Accuracy": float(
                np.mean(tile_correct[quality_truth])
            ),
            "threeWayAgreementRate": float(np.mean(agreement)),
            "accuracyWhenThreeWayAgree": float(
                np.mean(tile_correct[quality_truth & agreement])
            ),
        },
        "candidateHighConfidenceRules": rules,
        "note": (
            "Rules are exploratory selections on out-of-fold predictions, "
            "not an independent final validation set."
        ),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def _append_rule(
    rules: list[dict[str, object]],
    rows: list[dict[str, object]],
    groups: np.ndarray,
    selected: np.ndarray,
    tile_correct: np.ndarray,
    quality_truth: np.ndarray,
    *,
    quality_min: float | None = None,
    purity_min: float | None = None,
    gap_min: float | None = None,
    perceptual_hamming_max: int | None = None,
    reject_hamming_advantage: int | None = None,
    joint_margin_min: float | None = None,
) -> None:
            count = int(np.sum(selected))
            if not count:
                return
            per_video = []
            minimum_precision = 1.0
            for video in sorted(set(groups)):
                mask = np.asarray(
                    [
                        Path(str(row["sourceVideo"])).name == video
                        for row in rows
                    ]
                )
                chosen = selected & mask
                chosen_count = int(np.sum(chosen))
                value = (
                    float(np.mean(tile_correct[chosen]))
                    if chosen_count
                    else None
                )
                if chosen_count >= 5 and value is not None:
                    minimum_precision = min(minimum_precision, value)
                per_video.append(
                    {
                        "video": video,
                        "samples": chosen_count,
                        "precision": value,
                    }
                )
            rule: dict[str, object] = {
                    "qualityMinimum": quality_min,
                    "qualityNeighbourPurity15Minimum": purity_min,
                    "qualityNeighbourSimilarityGapMinimum": gap_min,
                    "perceptualHammingMaximum": perceptual_hamming_max,
                    "rejectPerceptualHammingAdvantage": (
                        reject_hamming_advantage
                    ),
                    "jointClassifierMarginMinimum": joint_margin_min,
                    "requireJointTileAgreement": (
                        joint_margin_min is not None
                    ),
                    "requireThreeWayAgreement": (
                        perceptual_hamming_max is None
                    ),
                    "requireFourWayAgreement": (
                        perceptual_hamming_max is not None
                    ),
                    "minimumTrainingClassSamples": 20,
                    "minimumTrainingClassVideos": 3,
                    "samples": count,
                    "coverageOfAllReviewed": float(np.mean(selected)),
                    "coverageOfAccepted": float(
                        np.sum(selected & quality_truth) / np.sum(quality_truth)
                    ),
                    "endToEndPrecision": float(
                        np.mean(tile_correct[selected])
                    ),
                    "minimumPerVideoPrecisionWithAtLeast5Selections": (
                        minimum_precision
                    ),
                    "perVideo": per_video,
                }
            rules.append(rule)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--split", choices=("video", "time-block"), default="video"
    )
    args = parser.parse_args()
    report = evaluate(
        args.dataset_root, args.output_dir, args.batch_size, args.split
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
