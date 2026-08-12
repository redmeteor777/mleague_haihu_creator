from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mleague_haihu_creator.tile_classifier import _normalized_face_rgb
from mleague_haihu_creator.training_candidate_extraction import (
    TILE_CLASS_FOLDERS,
)
from mleague_haihu_creator.tile_review_policy import (
    candidate_quality_tier,
    high_confidence_eligible,
)


@dataclass(frozen=True)
class LabelledSample:
    path: Path
    label: str
    source_video: str


def prepare_review_output(output: Path) -> None:
    """Reuse a completed fixed-name queue without overwriting review images."""
    if not output.exists():
        return
    generated_files = {
        "predictions.jsonl",
        "excluded_near_duplicates.jsonl",
        "summary.json",
        "README.md",
    }
    preserved_review_logs = {
        "classified_ge070_after_review.jsonl",
        "classified_lt030_after_review.jsonl",
        "rejected_ge070_after_review.jsonl",
        "rejected_lt030_after_review.jsonl",
        "rejected_unclassified_after_review.jsonl",
    }
    remaining_files = [
        path
        for path in output.rglob("*")
        if path.is_file()
        and path.relative_to(output).as_posix()
        not in generated_files | preserved_review_logs
    ]
    if remaining_files:
        raise FileExistsError(
            "review queue still contains candidate files: "
            f"{output} ({len(remaining_files)} files)"
        )
    for name in generated_files:
        (output / name).unlink(missing_ok=True)
    for directory in sorted(
        (path for path in output.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        directory.rmdir()


def _hog_feature(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.float32) / 255.0
    horizontal = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    vertical = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(
        horizontal,
        vertical,
        angleInDegrees=True,
    )
    angle = np.mod(angle, 180.0)
    cells = np.zeros((10, 6, 9), dtype=np.float32)
    for row in range(10):
        for column in range(6):
            cell_magnitude = magnitude[
                row * 8 : (row + 1) * 8,
                column * 8 : (column + 1) * 8,
            ].reshape(-1)
            cell_angle = angle[
                row * 8 : (row + 1) * 8,
                column * 8 : (column + 1) * 8,
            ].reshape(-1)
            bins = np.floor(cell_angle / 20.0).astype(int) % 9
            cells[row, column] = np.bincount(
                bins,
                weights=cell_magnitude,
                minlength=9,
            )[:9]
    blocks = []
    for row in range(9):
        for column in range(5):
            value = cells[row : row + 2, column : column + 2].reshape(-1)
            blocks.append(value / np.sqrt(np.dot(value, value) + 1e-6))
    return np.concatenate(blocks)


def extract_feature(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    rgb = _normalized_face_rgb(rgb)
    rgb = cv2.resize(rgb, (48, 80), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hog = _hog_feature(gray)
    colour = cv2.resize(
        rgb,
        (12, 20),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32) / 255.0
    return np.concatenate([hog, colour.reshape(-1)])


def _read_manifest(root: Path) -> dict[str, dict[str, Any]]:
    return {
        Path(record["path"]).name: record
        for record in map(
            json.loads,
            (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }


def _load_labelled(
    root: Path,
    records: dict[str, dict[str, Any]],
) -> list[LabelledSample]:
    values = []
    for label in TILE_CLASS_FOLDERS:
        for path in sorted((root / "classified" / "full" / label).glob("*")):
            if not path.is_file():
                continue
            record = records.get(path.name)
            if record is None:
                raise ValueError(f"labelled image is absent from manifest: {path}")
            values.append(
                LabelledSample(
                    path=path,
                    label=label,
                    source_video=str(record["sourceVideo"]),
                )
            )
    if not values:
        raise ValueError("no labelled full-hand tiles were found")
    return values


def _new_model() -> Any:
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=6.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    )


def _evaluate(
    features: np.ndarray,
    labels: np.ndarray,
    videos: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    true_values = []
    predicted_values = []
    probabilities = []
    margins = []
    folds = []
    for video in sorted(set(videos)):
        training = videos != video
        test = ~training
        model = _new_model()
        model.fit(features[training], labels[training])
        proba = model.predict_proba(features[test])
        classes = model[-1].classes_
        order = np.argsort(proba, axis=1)[:, ::-1]
        predicted = classes[order[:, 0]]
        top = proba[np.arange(len(order)), order[:, 0]]
        second = proba[np.arange(len(order)), order[:, 1]]
        true_values.extend(labels[test])
        predicted_values.extend(predicted)
        probabilities.extend(top)
        margins.extend(top - second)
        folds.append(
            {
                "sourceVideo": video,
                "samples": int(test.sum()),
                "top1Accuracy": float(np.mean(predicted == labels[test])),
            }
        )
    truth = np.asarray(true_values)
    predicted = np.asarray(predicted_values)
    probability = np.asarray(probabilities)
    margin = np.asarray(margins)
    correct = predicted == truth
    selected = probability >= threshold
    selected_count = int(selected.sum())
    selected_correct = int(correct[selected].sum())
    return {
        "splitPolicy": "leave_one_source_video_out",
        "folds": folds,
        "overall": {
            "samples": len(truth),
            "top1Accuracy": float(correct.mean()),
        },
        "highConfidence": {
            "minimumProbability": threshold,
            "samples": selected_count,
            "correct": selected_correct,
            "empiricalPrecision": (
                selected_correct / selected_count if selected_count else None
            ),
            "coverage": selected_count / len(truth),
            "minimumMarginObserved": (
                float(margin[selected].min()) if selected_count else None
            ),
        },
    }


def build_review_queue(
    root: Path,
    output: Path,
    *,
    threshold: float,
    copy_only: bool = False,
    review_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prepare_review_output(output)
    records = _read_manifest(root)
    labelled = _load_labelled(root, records)
    features = np.asarray([extract_feature(value.path) for value in labelled])
    labels = np.asarray([value.label for value in labelled])
    videos = np.asarray([value.source_video for value in labelled])
    evaluation = _evaluate(
        features,
        labels,
        videos,
        threshold=threshold,
    )
    high_confidence = evaluation["highConfidence"]
    if (
        high_confidence["samples"] < 100
        or high_confidence["empiricalPrecision"] is None
        or high_confidence["empiricalPrecision"] < 0.99
    ):
        raise RuntimeError(
            "cross-video high-confidence precision gate did not pass: "
            f"{high_confidence}"
        )
    model = _new_model()
    model.fit(features, labels)
    unclassified = sorted(
        value
        for value in (root / "unclassified").iterdir()
        if value.is_file()
    )
    unclassified_features = np.asarray(
        [extract_feature(value) for value in unclassified]
    )
    probabilities = model.predict_proba(unclassified_features)
    classes = model[-1].classes_
    order = np.argsort(probabilities, axis=1)[:, ::-1]
    predictions = []
    held_by_review_policy = 0
    for index, source in enumerate(unclassified):
        predicted = str(classes[order[index, 0]])
        probability = float(probabilities[index, order[index, 0]])
        second = float(probabilities[index, order[index, 1]])
        if probability < threshold:
            continue
        record = records.get(source.name)
        if record is None:
            raise ValueError(f"unclassified image is absent from manifest: {source}")
        quality_tier = candidate_quality_tier(record)
        eligible, policy_reason, required_probability = (
            high_confidence_eligible(
                review_policy,
                quality_tier=quality_tier,
                predicted_tile=predicted,
                probability=probability,
                margin=probability - second,
                fallback_probability=threshold,
            )
        )
        if not eligible:
            held_by_review_policy += 1
            continue
        relative = Path(predicted) / source.name
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        predictions.append(
            {
                "candidateId": record["candidateId"],
                "predictedTile": predicted,
                "probability": probability,
                "margin": probability - second,
                "qualityTier": quality_tier,
                "reviewPolicyReason": policy_reason,
                "requiredProbability": required_probability,
                "originalPath": str(source.relative_to(root)).replace("\\", "/"),
                "reviewPath": str(relative).replace("\\", "/"),
                "sourceVideo": record["sourceVideo"],
                "timestampSeconds": record["timestampSeconds"],
                "groupId": record["groupId"],
                "automaticallyConfirmed": False,
                "manualReviewRequired": True,
            }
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
        if copy_only:
            shutil.copy2(source, target)
        else:
            shutil.move(source, target)
    remaining_unclassified = sum(
        1 for value in (root / "unclassified").iterdir() if value.is_file()
    )
    summary = {
        "schemaVersion": 1,
        "artifactType": "high_confidence_tile_review_queue",
        "sourceDirectory": str(root),
        "outputDirectory": str(output),
        "classifier": {
            "kind": "hog_colour_rbf_svm",
            "labelledSamples": len(labelled),
            "labelledVideos": len(set(videos)),
            "classes": len(set(labels)),
        },
        "evaluation": evaluation,
        "predictionPolicy": {
            "minimumProbability": threshold,
            "originalsModified": not copy_only,
            "movedFromUnclassified": not copy_only,
            "copiedFromUnclassified": copy_only,
            "copiedToClassFolders": False,
            "automaticallyConfirmed": False,
            "manualReviewRequired": True,
            "classTierReviewPolicyApplied": review_policy is not None,
        },
        "counts": {
            "unclassifiedInput": len(unclassified),
            "highConfidenceReviewCandidates": len(predictions),
            "heldByReviewPolicy": held_by_review_policy,
            "unclassifiedRemaining": remaining_unclassified,
        },
        "manifest": "predictions.jsonl",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        f"""# 高信頼牌種予測・レビュー待ち

このフォルダは自動分類の確定結果ではない。
leave-one-video-out評価で定めた高信頼閾値を通過した候補だけを、
予測牌種ごとのフォルダへ{"コピー" if copy_only else "移動"}している。

- 高信頼候補は`unclassified`からこのフォルダへ{"コピー" if copy_only else "移動"}している。
- `classified`へは自動移動していない。
- 人が確認した画像だけを教師データとして確定する。
- 詳細は`predictions.jsonl`と`summary.json`を参照する。
""",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="review queue directory (default: <root>/predicted_high_confidence)",
    )
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument(
        "--copy-only",
        action="store_true",
        help="copy predictions while leaving unclassified files untouched",
    )
    parser.add_argument(
        "--review-policy",
        type=Path,
        help=(
            "class/tier policy JSON "
            "(default: <root>/tile_review_policy.json when present)"
        ),
    )
    args = parser.parse_args()
    output = args.output or args.root / "predicted_high_confidence"
    policy_path = args.review_policy
    if policy_path is None:
        candidate = args.root / "tile_review_policy.json"
        policy_path = candidate if candidate.is_file() else None
    review_policy = (
        json.loads(policy_path.read_text(encoding="utf-8"))
        if policy_path is not None
        else None
    )
    summary = build_review_queue(
        args.root,
        output,
        threshold=args.threshold,
        copy_only=args.copy_only,
        review_policy=review_policy,
    )
    print(
        json.dumps(
            {
                "outputDirectory": summary["outputDirectory"],
                "evaluation": summary["evaluation"],
                "counts": summary["counts"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
