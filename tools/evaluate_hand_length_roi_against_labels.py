from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mleague_haihu_creator.hand_band import (  # noqa: E402
    ANGLE_A_HAND_SEARCH_POLYGON,
    BAND_TO_COUNTS,
    build_hand_band_model_input,
    build_hand_band_model_input_from_path,
)


BANDS = ("count_13_14", "count_10_11", "count_7_8", "count_4_5")
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
EXPECTED_TILE_ASPECT = 0.64


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def infer_count_from_rectified_aspect(
    width: int, height: int, *, expected_tile_aspect: float = EXPECTED_TILE_ASPECT
) -> tuple[int, float]:
    if width <= 0 or height <= 0:
        raise ValueError("ROI dimensions must be positive")
    aspect = width / height
    count = min(
        (value for band in BANDS for value in BAND_TO_COUNTS[band]),
        key=lambda value: abs(aspect - value * expected_tile_aspect),
    )
    return count, abs(aspect - count * expected_tile_aspect)


def _band_for_count(count: int) -> str:
    for band in BANDS:
        if count in BAND_TO_COUNTS[band]:
            return band
    raise ValueError(f"unsupported count: {count}")


def _write_contact_sheet(
    records: list[dict[str, object]], output: Path, *, maximum: int = 100
) -> None:
    selected = records[:maximum]
    cell_width, cell_height = 320, 160
    columns = 5
    rows = max(1, (len(selected) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "black")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(selected):
        source = Path(str(record.get("roiImage") or record["sourceImage"]))
        with Image.open(source) as image:
            rgb = image.convert("RGB")
            rgb.thumbnail((cell_width, cell_height - 28))
            left = index % columns * cell_width + (cell_width - rgb.width) // 2
            top = index // columns * cell_height
            sheet.paste(rgb, (left, top))
        text = f"{record['labelBand']} -> {record.get('inferredBand', 'no_roi')}"
        draw.text(
            (index % columns * cell_width + 4, index // columns * cell_height + 136),
            text,
            fill="white",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=90)


def _evaluate_one(
    path: Path,
    band: str,
    roi_root: Path,
    use_angle_a_search_polygon: bool,
    rectify_angle_a_search_band: bool,
) -> dict[str, object]:
    if use_angle_a_search_polygon:
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        model_input = build_hand_band_model_input(
            rgb,
            length_search_polygon=ANGLE_A_HAND_SEARCH_POLYGON,
            rectify_length_search_band=rectify_angle_a_search_band,
        )
    else:
        model_input = build_hand_band_model_input_from_path(path)
    row = model_input.length_row_rgb
    record: dict[str, object] = {
        "sourceImage": path.resolve().as_posix(),
        "sourceSha256": _sha256(path),
        "labelBand": band,
        "rowDetected": row is not None,
        "geometryScore": model_input.length_geometry_score,
        "inferredCount": None,
        "inferredBand": None,
        "aspectResidual": None,
        "bandMatched": False,
    }
    if row is not None:
        roi_path = roi_root / band / f"{path.stem}.png"
        roi_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(row).save(roi_path)
        count, residual = infer_count_from_rectified_aspect(
            row.shape[1], row.shape[0]
        )
        inferred_band = _band_for_count(count)
        record.update(
            {
                "roiWidth": int(row.shape[1]),
                "roiHeight": int(row.shape[0]),
                "roiImage": roi_path.resolve().as_posix(),
                "inferredCount": count,
                "inferredBand": inferred_band,
                "aspectResidual": round(residual, 6),
                "bandMatched": inferred_band == band,
            }
        )
    return record


def evaluate(
    *,
    training_root: Path,
    output_root: Path,
    bands: tuple[str, ...] = BANDS,
    workers: int = 4,
    maximum_per_band: int | None = None,
    use_angle_a_search_polygon: bool = False,
    rectify_angle_a_search_band: bool = False,
) -> dict[str, object]:
    if not bands or any(band not in BANDS for band in bands):
        raise ValueError(f"bands must be selected from {BANDS}")
    if workers < 1:
        raise ValueError("workers must be positive")
    if maximum_per_band is not None and maximum_per_band < 1:
        raise ValueError("maximum_per_band must be positive")
    records: list[dict[str, object]] = []
    source_counts: dict[str, int] = {}
    for band in bands:
        folder = training_root / band
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        paths = tuple(
            path
            for path in sorted(folder.iterdir(), key=lambda value: value.name)
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            raise ValueError(f"label band has no images: {band}")
        source_count = len(paths)
        source_counts[band] = source_count
        if maximum_per_band is not None and len(paths) > maximum_per_band:
            indices = [
                round(index * (len(paths) - 1) / (maximum_per_band - 1))
                if maximum_per_band > 1
                else len(paths) // 2
                for index in range(maximum_per_band)
            ]
            paths = tuple(paths[index] for index in indices)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            evaluated = executor.map(
                partial(
                    _evaluate_one,
                    band=band,
                    roi_root=output_root / "rois",
                    use_angle_a_search_polygon=use_angle_a_search_polygon,
                    rectify_angle_a_search_band=rectify_angle_a_search_band,
                ),
                # Keep the experimental search envelope explicit; production
                # and training continue to use the same default path.
                paths,
            )
            for index, record in enumerate(evaluated, start=1):
                records.append(record)
                if index % 100 == 0 or index == len(paths):
                    print(f"{band}: {index}/{len(paths)}", flush=True)

    per_band = {}
    for band in bands:
        rows = [record for record in records if record["labelBand"] == band]
        detected = sum(bool(record["rowDetected"]) for record in rows)
        matched = sum(bool(record["bandMatched"]) for record in rows)
        per_band[band] = {
            "sourceLabelCount": source_counts[band],
            "labelCount": len(rows),
            "rowDetectedCount": detected,
            "rowDetectionRate": round(detected / len(rows), 6),
            "bandMatchedCount": matched,
            "bandMatchRate": round(matched / len(rows), 6),
        }
    failures = [record for record in records if not bool(record["bandMatched"])]
    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hand_length_roi_manual_label_diagnostic",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "trainingRoot": training_root.resolve().as_posix(),
        "evaluatedBands": list(bands),
        "expectedTileAspect": EXPECTED_TILE_ASPECT,
        "workerCount": workers,
        "maximumPerBand": maximum_per_band,
        "angleASearchPolygonEnabled": use_angle_a_search_polygon,
        "angleASearchBandRectified": rectify_angle_a_search_band,
        "totalLabelCount": len(records),
        "rowDetectedCount": sum(bool(record["rowDetected"]) for record in records),
        "bandMatchedCount": sum(bool(record["bandMatched"]) for record in records),
        "perBand": per_band,
        "records": records,
        "limitations": [
            "labels were assigned manually from full frames",
            "aspect compatibility does not prove that the ROI contains only the concealed hand",
            "this artifact is diagnostic and cannot decide production accuracy or overall goal completion",
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_contact_sheet(failures, output_root / "mismatches.jpg")
    _write_contact_sheet(records, output_root / "sample_all.jpg")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--training-root",
        type=Path,
        default=ROOT / "tmp/hand_label_material/sort_by_count",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "tmp/hand_length_roi_evaluation",
    )
    parser.add_argument(
        "--band",
        action="append",
        choices=BANDS,
        help="label band to evaluate; repeat as needed (default: all bands)",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--maximum-per-band", type=int)
    parser.add_argument("--angle-a-search-polygon", action="store_true")
    parser.add_argument("--rectify-angle-a-search-band", action="store_true")
    args = parser.parse_args()
    payload = evaluate(
        training_root=args.training_root.resolve(),
        output_root=args.output_root.resolve(),
        bands=tuple(args.band or BANDS),
        workers=args.workers,
        maximum_per_band=args.maximum_per_band,
        use_angle_a_search_polygon=args.angle_a_search_polygon,
        rectify_angle_a_search_band=args.rectify_angle_a_search_band,
    )
    print(json.dumps({key: payload[key] for key in ("totalLabelCount", "rowDetectedCount", "bandMatchedCount", "perBand")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
