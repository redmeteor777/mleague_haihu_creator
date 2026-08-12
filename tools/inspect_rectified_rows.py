from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mleague_haihu_creator.hand_vision import detect_hand_row
from mleague_haihu_creator.tile_faces import detect_row_geometry, rectify_hand_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cells: list[Image.Image] = []
    for path in sorted(args.frames.glob("*.jpg")):
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        hand_candidate = detect_hand_row(rgb)
        if hand_candidate is None or hand_candidate.score < 120:
            continue
        geometry = detect_row_geometry(rgb)
        if geometry is None:
            continue
        rectified = Image.fromarray(rectify_hand_row(rgb, geometry))
        rectified.thumbnail((640, 200), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (640, 230), "black")
        cell.paste(rectified, (0, 30))
        ImageDraw.Draw(cell).text(
            (8, 6), f"{path.name} score={geometry.score:.1f}", fill="yellow"
        )
        cells.append(cell)
        if len(cells) == 16:
            break

    sheet = Image.new("RGB", (2560, 920), "black")
    for index, cell in enumerate(cells):
        sheet.paste(cell, ((index % 4) * 640, (index // 4) * 230))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=92)
    print(f"wrote {len(cells)} rows: {args.output}")


if __name__ == "__main__":
    main()
