from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mleague_haihu_creator.hand_vision import detect_hand_row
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
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rectified-output", type=Path)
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
    if args.rectified_output:
        args.rectified_output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(row).save(args.rectified_output)
    tiles = split_aligned_tiles(row, args.count)
    sheet = Image.new("RGB", (args.count * 90, 170), "black")
    for index, tile in enumerate(tiles):
        image = Image.fromarray(tile)
        image.thumbnail((80, 140), Image.Resampling.LANCZOS)
        x = index * 90 + 5
        sheet.paste(image, (x, 25))
        ImageDraw.Draw(sheet).text((x, 5), str(index + 1), fill="yellow")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=95)


if __name__ == "__main__":
    main()
