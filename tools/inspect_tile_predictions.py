from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mleague_haihu_creator.hand_vision import detect_hand_row
from mleague_haihu_creator.tile_classifier import (
    TileEmbeddingClassifier,
    TileExemplarClassifier,
    TileGlyphTemplateClassifier,
    TileNormalizedGlyphClassifier,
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
    parser.add_argument("frame", type=Path)
    parser.add_argument(
        "--count", required=True, type=int, choices=VALID_CONCEALED_TILE_COUNTS
    )
    parser.add_argument("--templates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--embedding", action="store_true")
    parser.add_argument("--glyph", action="store_true")
    parser.add_argument("--normalized-glyph", action="store_true")
    parser.add_argument("--calibration-dir", type=Path)
    args = parser.parse_args()
    with Image.open(args.frame) as source:
        rgb = np.asarray(source.convert("RGB"))
    geometry = detect_row_geometry(rgb)
    if geometry is None:
        raise SystemExit("row not found")
    broad = detect_hand_row(rgb)
    if broad is not None:
        geometry = extend_row_geometry(
            geometry, horizontal_bounds=(broad.box[0], broad.box[2])
        )
    row = trim_rectified_row(rectify_hand_row(rgb, geometry))
    tiles = split_aligned_tiles(row, args.count)
    if args.calibration_dir:
        classifier = TileExemplarClassifier(args.calibration_dir)
    elif args.normalized_glyph:
        classifier = TileNormalizedGlyphClassifier(args.templates)
    elif args.glyph:
        classifier = TileGlyphTemplateClassifier(args.templates)
    elif args.embedding:
        classifier = TileEmbeddingClassifier(args.templates)
    else:
        classifier = TileTemplateClassifier(args.templates)
    sheet = Image.new("RGB", (args.count * 100, 200), "black")
    draw = ImageDraw.Draw(sheet)
    prediction_rows = []
    for index, tile in enumerate(tiles):
        predictions = classifier.predict(tile)
        prediction_rows.append(
            {
                "position": index + 1,
                "cropWidth": int(tile.shape[1]),
                "candidates": [
                    {"tileCode": value.code, "score": round(value.score, 6)}
                    for value in predictions
                ],
            }
        )
        image = Image.fromarray(tile)
        image.thumbnail((90, 130), Image.Resampling.LANCZOS)
        x = index * 100 + 5
        sheet.paste(image, (x, 45))
        draw.text((x, 5), "/".join(str(value.code) for value in predictions), fill="yellow")
        draw.text((x, 22), f"{predictions[0].score:.3f}", fill="white")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=95)
    if args.json_output:
        payload = {
            "schemaVersion": 1,
            "artifactType": "video_only_tile_predictions",
            "productionInputEligible": True,
            "sourceFrame": str(args.frame.resolve()),
            "expectedVisibleTileCount": args.count,
            "classifier": classifier.__class__.__name__,
            "geometry": {
                "corners": [list(value) for value in geometry.corners],
                "score": geometry.score,
            },
            "tiles": prediction_rows,
        }
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
