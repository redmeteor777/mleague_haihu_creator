from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


@dataclass(frozen=True)
class HandRowCandidate:
    box: tuple[int, int, int, int]
    component_area: int
    fill_ratio: float
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "box": list(self.box),
            "componentArea": self.component_area,
            "fillRatio": round(self.fill_ratio, 4),
            "score": round(self.score, 4),
        }


def _light_face_mask(rgb: np.ndarray) -> np.ndarray:
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    mean = rgb.mean(axis=2)
    return (maximum > 145) & ((maximum - minimum) < 85) & (mean > 145)


def detect_hand_row(rgb: np.ndarray) -> HandRowCandidate | None:
    """Locate the connected light region containing a broadcast hand row.

    This first-stage detector deliberately returns a generous box. Tile-face
    quadrilateral fitting and classification happen later; here false negatives
    are more expensive than sponsor/table pixels included around the row.
    """
    height, width = rgb.shape[:2]
    left = round(width * 0.05)
    right = round(width * 0.95)
    top = round(height * 0.25)
    bottom = round(height * 0.86)
    region = rgb[top:bottom, left:right]
    mask = _light_face_mask(region)
    labels, _ = ndimage.label(mask)

    best: HandRowCandidate | None = None
    for label, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        box_width = x_slice.stop - x_slice.start
        box_height = y_slice.stop - y_slice.start
        if box_width <= 200 or box_height <= 35:
            continue
        if box_width / box_height <= 1.8:
            continue
        area = int(np.count_nonzero(labels[slices] == label))
        fill = area / (box_width * box_height)
        if fill <= 0.08:
            continue
        score = box_width * fill
        candidate = HandRowCandidate(
            box=(
                left + x_slice.start,
                top + y_slice.start,
                left + x_slice.stop,
                top + y_slice.stop,
            ),
            component_area=area,
            fill_ratio=fill,
            score=score,
        )
        if best is None or candidate.score > best.score:
            best = candidate
    return best


def make_candidate_contact_sheet(
    image_paths: Iterable[Path],
    output: Path,
    *,
    minimum_score: float = 120.0,
    columns: int = 4,
    rows: int = 4,
) -> int:
    cells: list[Image.Image] = []
    for path in image_paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
            candidate = detect_hand_row(np.asarray(image))
            if candidate is None or candidate.score < minimum_score:
                continue
            left, top, right, bottom = candidate.box
            pad_x = round((right - left) * 0.03)
            pad_y = round((bottom - top) * 0.08)
            crop = image.crop(
                (
                    max(0, left - pad_x),
                    max(0, top - pad_y),
                    min(image.width, right + pad_x),
                    min(image.height, bottom + pad_y),
                )
            )
            crop.thumbnail((640, 240), Image.Resampling.LANCZOS)
            cell = Image.new("RGB", (640, 270), "black")
            cell.paste(crop, (0, 30))
            draw = ImageDraw.Draw(cell)
            draw.text((8, 6), f"{path.name} score={candidate.score:.1f}", fill="yellow")
            cells.append(cell)
            if len(cells) == columns * rows:
                break

    sheet = Image.new("RGB", (columns * 640, rows * 270), "black")
    for index, cell in enumerate(cells):
        sheet.paste(cell, ((index % columns) * 640, (index // columns) * 270))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)
    return len(cells)
