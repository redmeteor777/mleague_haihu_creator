from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from mleague_haihu_creator.hand_vision import detect_hand_row
from mleague_haihu_creator.tile_classifier import (
    TileEmbeddingClassifier,
    TileGlyphTemplateClassifier,
    TileNormalizedGlyphClassifier,
    TilePixelExemplarClassifier,
    TileTemplateClassifier,
)
from mleague_haihu_creator.tile_faces import (
    VALID_CONCEALED_TILE_COUNTS,
    detect_row_geometry,
    extend_row_geometry,
    rectify_hand_row,
    split_aligned_tiles,
    trim_rectified_row,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", nargs="+", type=Path)
    parser.add_argument(
        "--count", required=True, type=int, choices=VALID_CONCEALED_TILE_COUNTS
    )
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument(
        "--classifier",
        choices=("template", "embedding", "glyph", "normalized-glyph", "exemplar-pixel"),
        required=True,
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--json-output", required=True, type=Path)
    parser.add_argument("--median-row-output", type=Path)
    args = parser.parse_args()

    rectified_rows: list[np.ndarray] = []
    geometries = []
    for path in args.frames:
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        geometry = detect_row_geometry(rgb, expected_tile_counts=(args.count,))
        if geometry is None:
            raise SystemExit(f"row not found: {path}")
        broad = detect_hand_row(rgb)
        if broad is not None:
            geometry = extend_row_geometry(
                geometry, horizontal_bounds=(broad.box[0], broad.box[2])
            )
        row = trim_rectified_row(rectify_hand_row(rgb, geometry))
        rectified_rows.append(row)
        geometries.append(
            {"frame": str(path.resolve()), "corners": [list(v) for v in geometry.corners]}
        )

    reference = rectified_rows[len(rectified_rows) // 2]
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    aligned_rows = []
    alignment_scores = []
    for row in rectified_rows:
        resized = cv2.resize(
            row, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        moving_gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            score, warp = cv2.findTransformECC(
                reference_gray,
                moving_gray,
                warp,
                cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
            )
            aligned = cv2.warpAffine(
                resized,
                warp,
                (reference.shape[1], reference.shape[0]),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        except cv2.error:
            score = 0.0
            aligned = resized
        aligned_rows.append(aligned)
        alignment_scores.append(float(score))
    stable_rows = [
        row for row, score in zip(aligned_rows, alignment_scores, strict=True)
        if score >= 0.90
    ]
    if not stable_rows:
        best_index = int(np.argmax(alignment_scores))
        stable_rows = [aligned_rows[best_index]]
    median_row = np.median(np.stack(stable_rows), axis=0).round().astype(np.uint8)
    if args.median_row_output:
        args.median_row_output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(median_row).save(args.median_row_output)
    median_tiles = split_aligned_tiles(median_row, args.count)
    if args.classifier == "exemplar-pixel":
        if args.calibration_dir is None:
            raise SystemExit("--calibration-dir is required for exemplar-pixel")
        classifier = TilePixelExemplarClassifier(args.calibration_dir)
    elif args.templates is None:
        raise SystemExit("--templates is required for rendered-template classifiers")
    elif args.classifier == "embedding":
        classifier = TileEmbeddingClassifier(args.templates)
    elif args.classifier == "normalized-glyph":
        classifier = TileNormalizedGlyphClassifier(args.templates)
    elif args.classifier == "glyph":
        classifier = TileGlyphTemplateClassifier(args.templates)
    else:
        classifier = TileTemplateClassifier(args.templates)

    sheet = Image.new("RGB", (args.count * 100, 200), "black")
    draw = ImageDraw.Draw(sheet)
    prediction_rows = []
    for index, tile in enumerate(median_tiles):
        predictions = classifier.predict(tile)
        x = index * 100 + 5
        image = Image.fromarray(tile)
        image.thumbnail((90, 130), Image.Resampling.LANCZOS)
        sheet.paste(image, (x, 45))
        draw.text((x, 5), "/".join(str(v.code) for v in predictions), fill="yellow")
        draw.text((x, 22), f"{predictions[0].score:.3f}", fill="white")
        prediction_rows.append(
            {
                "position": index + 1,
                "candidates": [
                    {"tileCode": value.code, "score": round(value.score, 6)}
                    for value in predictions
                ],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=95)
    payload = {
        "schemaVersion": 1,
        "artifactType": "video_only_temporal_tile_predictions",
        "productionInputEligible": True,
        "sourceFrames": [str(path.resolve()) for path in args.frames],
        "expectedVisibleTileCount": args.count,
        "classifier": classifier.__class__.__name__,
        "aggregation": "rectified-row ECC alignment followed by RGB median and one split",
        "alignmentScores": alignment_scores,
        "stableFrameThreshold": 0.90,
        "stableFrameCount": len(stable_rows),
        "geometries": geometries,
        "tiles": prediction_rows,
    }
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
