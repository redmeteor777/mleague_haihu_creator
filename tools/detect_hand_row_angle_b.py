from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.round_observation import visual_distance  # noqa: E402


CANDIDATE_DISTANCE_THRESHOLD = 0.12
ANGLE_B_SEARCH_REGION = (0.27, 0.50, 0.79, 0.75)
ANGLE_B_MINIMUM_WIDTH_RATIO = 0.24
ANGLE_B_MAXIMUM_WIDTH_RATIO = 0.55
ANGLE_B_MINIMUM_HEIGHT_RATIO = 0.07
ANGLE_B_MAXIMUM_HEIGHT_RATIO = 0.25
ANGLE_B_MINIMUM_ASPECT_RATIO = 2.0
ANGLE_B_MINIMUM_FILL_RATIO = 0.16
ANGLE_B_MAXIMUM_RIGHT_RATIO = 0.80
ANGLE_B_MINIMUM_SCORE = 28.0
ANGLE_A_BANDS = ("count_13_14", "count_10_11", "count_7_8", "count_4_5")


@dataclass(frozen=True)
class AngleBHandRowCandidate:
    box: tuple[int, int, int, int]
    component_area: int
    fill_ratio: float
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "box": list(self.box),
            "componentArea": self.component_area,
            "fillRatio": round(self.fill_ratio, 6),
            "score": round(self.score, 6),
        }


def _light_low_saturation_mask(rgb: np.ndarray) -> np.ndarray:
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    mean = rgb.mean(axis=2)
    return (maximum > 145) & ((maximum - minimum) < 85) & (mean > 145)


def detect_hand_row_angle_b(rgb: np.ndarray) -> AngleBHandRowCandidate | None:
    """Detect a coarse hand-row component in the diagnostic angle-B layout.

    Angle B is deliberately kept separate from the production angle-A detector.
    The search region excludes the broad left-side arm/table-edge area and the
    normal angle-A row, which extends much farther toward the right edge.
    """
    height, width = rgb.shape[:2]
    left = round(width * ANGLE_B_SEARCH_REGION[0])
    top = round(height * ANGLE_B_SEARCH_REGION[1])
    right = round(width * ANGLE_B_SEARCH_REGION[2])
    bottom = round(height * ANGLE_B_SEARCH_REGION[3])
    region = rgb[top:bottom, left:right]
    mask = _light_low_saturation_mask(region)
    labels, _ = ndimage.label(mask)

    best: AngleBHandRowCandidate | None = None
    for label, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        box_width = x_slice.stop - x_slice.start
        box_height = y_slice.stop - y_slice.start
        width_ratio = box_width / width
        height_ratio = box_height / height
        if not ANGLE_B_MINIMUM_WIDTH_RATIO <= width_ratio <= ANGLE_B_MAXIMUM_WIDTH_RATIO:
            continue
        if not ANGLE_B_MINIMUM_HEIGHT_RATIO <= height_ratio <= ANGLE_B_MAXIMUM_HEIGHT_RATIO:
            continue
        if box_width / box_height < ANGLE_B_MINIMUM_ASPECT_RATIO:
            continue
        absolute_right = left + x_slice.stop
        if absolute_right / width > ANGLE_B_MAXIMUM_RIGHT_RATIO:
            continue
        area = int(np.count_nonzero(labels[slices] == label))
        fill_ratio = area / (box_width * box_height)
        if fill_ratio < ANGLE_B_MINIMUM_FILL_RATIO:
            continue
        score = box_width * fill_ratio
        if score < ANGLE_B_MINIMUM_SCORE:
            continue
        candidate = AngleBHandRowCandidate(
            box=(
                left + x_slice.start,
                top + y_slice.start,
                absolute_right,
                top + y_slice.stop,
            ),
            component_area=area,
            fill_ratio=fill_ratio,
            score=score,
        )
        if best is None or candidate.score > best.score:
            best = candidate
    return best


def _signature(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    reduced = cv2.resize(rgb, (32, 18), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(reduced, cv2.COLOR_RGB2HSV).astype(np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_angle_b_review_candidates(
    predictions_path: Path,
    reference_image: Path,
    *,
    threshold: float = CANDIDATE_DISTANCE_THRESHOLD,
) -> list[dict[str, object]]:
    payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    reference = _signature(reference_image)
    candidates: list[dict[str, object]] = []
    for record in payload["records"]:
        image_path = Path(record["outputImage"])
        distance = visual_distance(reference, _signature(image_path))
        if distance < threshold:
            candidates.append(
                {
                    "candidateIndex": len(candidates) + 1,
                    "observationRef": record["observationRef"],
                    "windowIndex": record["windowIndex"],
                    "shotIndex": record["shotIndex"],
                    "distance": round(distance, 8),
                    "sourceImage": image_path.as_posix(),
                }
            )
    return candidates


def make_review_sheets(
    candidates: list[dict[str, object]], output_dir: Path
) -> list[int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: list[int] = []
    for sheet_index, start in enumerate(range(0, len(candidates), 25), start=1):
        page = candidates[start : start + 25]
        sheet = Image.new("RGB", (5 * 320, 5 * 205), "black")
        for cell_index, record in enumerate(page):
            with Image.open(record["sourceImage"]) as source:
                image = source.convert("RGB")
                image.thumbnail((320, 180), Image.Resampling.LANCZOS)
            cell = Image.new("RGB", (320, 205), "black")
            cell.paste(image, ((320 - image.width) // 2, 0))
            ImageDraw.Draw(cell).text(
                (4, 184),
                f"C{record['candidateIndex']:03d} w{record['windowIndex']} s{record['shotIndex']:04d}",
                fill="white",
            )
            sheet.paste(cell, ((cell_index % 5) * 320, (cell_index // 5) * 205))
        sheet.save(output_dir / f"review_sheet_{sheet_index:02d}.jpg", quality=94)
        counts.append(len(page))
    return counts


def prepare_review(
    predictions_path: Path, reference_image: Path, output_root: Path
) -> dict[str, object]:
    candidates = find_angle_b_review_candidates(predictions_path, reference_image)
    sheet_counts = make_review_sheets(candidates, output_root / "review_sheets")
    payload = {
        "schemaVersion": 1,
        "artifactType": "angle_b_manual_review_material",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "sourcePredictions": predictions_path.as_posix(),
        "sourcePredictionsSha256": _sha256(predictions_path),
        "referenceImage": reference_image.as_posix(),
        "distanceThresholdExclusive": CANDIDATE_DISTANCE_THRESHOLD,
        "candidateCount": len(candidates),
        "reviewSheetCellCounts": sheet_counts,
        "candidates": candidates,
    }
    manifest = output_root / "candidate_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def materialize_confirmed(
    candidate_manifest: Path, confirmation_path: Path, output_root: Path
) -> dict[str, object]:
    candidates_payload = json.loads(candidate_manifest.read_text(encoding="utf-8"))
    confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
    confirmed_refs = set(confirmation["confirmedObservationRefs"])
    records = {
        record["observationRef"]: record for record in candidates_payload["candidates"]
    }
    unknown = sorted(confirmed_refs - records.keys())
    if unknown:
        raise ValueError(f"unknown confirmed observation refs: {unknown}")
    confirmed_dir = output_root / "confirmed"
    confirmed_dir.mkdir(parents=True, exist_ok=True)
    for observation_ref in sorted(confirmed_refs):
        source = Path(records[observation_ref]["sourceImage"])
        shutil.copy2(source, confirmed_dir / source.name)
    payload = {
        "schemaVersion": 1,
        "artifactType": "angle_b_diagnostic_manual_confirmation",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "candidateCount": len(records),
        "confirmedCount": len(confirmed_refs),
        "confirmedObservationRefs": sorted(confirmed_refs),
    }
    (output_root / "confirmation_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def _angle_a_population(angle_a_root: Path) -> list[Path]:
    return sorted(
        path
        for band in ANGLE_A_BANDS
        for path in (angle_a_root / band).glob("*.jpg")
    )


def evaluate_diagnostic_detector(
    confirmed_dir: Path,
    angle_a_root: Path,
    output_path: Path,
    *,
    angle_a_sample_size: int = 100,
    seed: int = 20260811,
) -> dict[str, object]:
    confirmed = sorted(confirmed_dir.glob("*.jpg"))
    population = _angle_a_population(angle_a_root)
    if len(population) < angle_a_sample_size:
        raise ValueError("angle-A population is smaller than requested sample")
    angle_a_sample = random.Random(seed).sample(population, angle_a_sample_size)

    def result(path: Path) -> dict[str, object]:
        with Image.open(path) as source:
            candidate = detect_hand_row_angle_b(np.asarray(source.convert("RGB")))
        return {
            "image": path.as_posix(),
            "detected": candidate is not None,
            "candidate": None if candidate is None else candidate.to_dict(),
        }

    confirmed_results = [result(path) for path in confirmed]
    angle_a_results = [result(path) for path in angle_a_sample]
    b_detected = sum(bool(row["detected"]) for row in confirmed_results)
    a_detected = sum(bool(row["detected"]) for row in angle_a_results)
    payload = {
        "schemaVersion": 1,
        "artifactType": "angle_b_detector_diagnostic_evaluation",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "limitations": [
            "confirmed angle-B images were selected by manual diagnostic review",
            "the angle-B set was also used to calibrate this diagnostic detector",
            "rates are diagnostic in-sample measurements, not production accuracy",
        ],
        "angleB": {
            "detected": b_detected,
            "total": len(confirmed_results),
            "detectionRate": None
            if not confirmed_results
            else round(b_detected / len(confirmed_results), 6),
        },
        "angleA": {
            "falsePositive": a_detected,
            "total": len(angle_a_results),
            "falsePositiveRate": None
            if not angle_a_results
            else round(a_detected / len(angle_a_results), 6),
            "sampleSeed": seed,
            "populationCount": len(population),
        },
        "angleBResults": confirmed_results,
        "angleAResults": angle_a_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diagnostic angle-B hand-row detector")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-review")
    prepare.add_argument("--predictions", type=Path, required=True)
    prepare.add_argument("--reference-image", type=Path, required=True)
    prepare.add_argument("--output-root", type=Path, required=True)
    confirm = subparsers.add_parser("materialize-confirmed")
    confirm.add_argument("--candidate-manifest", type=Path, required=True)
    confirm.add_argument("--confirmation", type=Path, required=True)
    confirm.add_argument("--output-root", type=Path, required=True)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--confirmed-dir", type=Path, required=True)
    evaluate.add_argument("--angle-a-root", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--angle-a-sample-size", type=int, default=100)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "prepare-review":
        payload = prepare_review(args.predictions, args.reference_image, args.output_root)
    elif args.command == "materialize-confirmed":
        payload = materialize_confirmed(
            args.candidate_manifest, args.confirmation, args.output_root
        )
    else:
        payload = evaluate_diagnostic_detector(
            args.confirmed_dir,
            args.angle_a_root,
            args.output,
            angle_a_sample_size=args.angle_a_sample_size,
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
