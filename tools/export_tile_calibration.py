from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mleague_haihu_creator.hand_vision import detect_hand_row
from mleague_haihu_creator.tile_faces import (
    VALID_CONCEALED_TILE_COUNTS,
    detect_row_geometry,
    extend_row_geometry,
    rectify_hand_row,
    split_aligned_tiles,
    trim_rectified_row,
)


def tile_codes(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frame", type=Path)
    parser.add_argument("--labels", required=True, type=tile_codes)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timestamp", required=True, type=float)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--player-slot", required=True, type=int)
    args = parser.parse_args()
    if len(args.labels) not in VALID_CONCEALED_TILE_COUNTS:
        allowed = ", ".join(str(value) for value in VALID_CONCEALED_TILE_COUNTS)
        raise SystemExit(f"labels must contain one of these tile counts: {allowed}")

    with Image.open(args.frame) as source:
        rgb = np.asarray(source.convert("RGB"))
    geometry = detect_row_geometry(rgb, expected_tile_counts=(len(args.labels),))
    if geometry is None:
        raise SystemExit("row not found")
    broad = detect_hand_row(rgb)
    if broad is not None:
        geometry = extend_row_geometry(
            geometry, horizontal_bounds=(broad.box[0], broad.box[2])
        )
    row = trim_rectified_row(rectify_hand_row(rgb, geometry))
    tiles = split_aligned_tiles(row, len(args.labels))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for index, (tile, code) in enumerate(zip(tiles, args.labels, strict=True), start=1):
        filename = f"tile_{index:02d}_{code}.png"
        Image.fromarray(tile).save(args.output_dir / filename)
        items.append(
            {
                "index": index,
                "tileCode": code,
                "image": filename,
                "labelSource": "reference_raw_assisted",
            }
        )
    manifest = {
        "schemaVersion": 1,
        "artifactType": "reference_assisted_tile_calibration",
        "productionInputEligible": False,
        "sourceFrame": str(args.frame.resolve()),
        "timestampSeconds": args.timestamp,
        "roundId": args.round_id,
        "playerSlot": args.player_slot,
        "geometry": {
            "corners": [list(value) for value in geometry.corners],
            "score": geometry.score,
        },
        "tiles": items,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
