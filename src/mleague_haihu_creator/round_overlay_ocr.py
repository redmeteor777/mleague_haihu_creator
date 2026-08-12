from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence
import unicodedata

import numpy as np
from PIL import Image

from .participant_panel import windows_ocr
from .player_panel import NormalizedBox, extract_normalized_patch


# Exclude the rounded white border; it causes Windows OCR to treat the whole
# overlay as one graphic instead of three glyphs.
ROUND_LABEL_ROI: NormalizedBox = (0.036, 0.050, 0.124, 0.101)
_ROUND_PATTERN = re.compile(r"([東南西])([1-4])局")
_KANJI_DIGITS = str.maketrans({"一": "1", "二": "2", "三": "3", "四": "4"})


@dataclass(frozen=True)
class RoundOverlayReading:
    image: str
    label: str | None
    raw_text: str
    evidence_image: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "label": self.label,
            "rawText": self.raw_text,
            "evidenceImage": self.evidence_image,
            "status": "resolved" if self.label is not None else "unresolved",
            "method": "windows_ocr_isolated_round_overlay",
            "manualLabelsUsed": False,
        }


def normalize_round_label(text: str) -> str | None:
    normalized = unicodedata.normalize("NFKC", text).translate(_KANJI_DIGITS)
    compact = re.sub(r"\s+", "", normalized)
    match = _ROUND_PATTERN.search(compact)
    return "".join(match.groups()) + "局" if match else None


def _fit_round_patch(
    canvas: np.ndarray,
    patch: np.ndarray,
    *,
    top: int,
    cell_width: int,
    cell_height: int,
) -> None:
    if patch.size == 0:
        return
    padding_x = 30
    padding_y = 18
    available_width = cell_width - 2 * padding_x
    available_height = cell_height - 2 * padding_y
    scale = min(
        available_width / patch.shape[1],
        available_height / patch.shape[0],
    )
    target_width = max(1, round(patch.shape[1] * scale))
    target_height = max(1, round(patch.shape[0] * scale))
    resized = np.asarray(
        Image.fromarray(patch).resize(
            (target_width, target_height), Image.Resampling.LANCZOS
        )
    )
    gray = np.asarray(Image.fromarray(resized).convert("L"))
    # OCR is markedly more stable with conventional dark text on a light
    # background than with the broadcast's white-on-translucent design.
    monochrome = np.where(gray >= 165, 0, 255).astype(np.uint8)
    resized = np.repeat(monochrome[:, :, None], 3, axis=2)
    left = (cell_width - target_width) // 2
    cell_top = top + (cell_height - target_height) // 2
    canvas[
        cell_top : cell_top + target_height,
        left : left + target_width,
    ] = resized


def build_round_overlay_ocr_sheet(
    image_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    roi: NormalizedBox = ROUND_LABEL_ROI,
    cell_width: int = 900,
    cell_height: int = 220,
) -> tuple[Path, tuple[tuple[int, int, int, int], ...]]:
    if not image_paths:
        raise ValueError("at least one round-overlay image is required")
    canvas = np.full(
        (cell_height * len(image_paths), cell_width, 3), 255, dtype=np.uint8
    )
    cells = []
    for index, image_path in enumerate(image_paths):
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        top = index * cell_height
        _fit_round_patch(
            canvas,
            extract_normalized_patch(rgb, roi),
            top=top,
            cell_width=cell_width,
            cell_height=cell_height,
        )
        cells.append((0, top, cell_width, cell_height))
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(target)
    return target, tuple(cells)


def _cell_text(
    ocr_payload: Mapping[str, Any],
    cell: tuple[int, int, int, int],
) -> str:
    left, top, width, height = cell
    selected: list[tuple[float, float, str]] = []
    for line in ocr_payload.get("lines", []):
        for word in line.get("words", []):
            x = float(word["x"]) + float(word["width"]) / 2
            y = float(word["y"]) + float(word["height"]) / 2
            if left <= x < left + width and top <= y < top + height:
                selected.append((y, x, str(word["text"])))
    # The overlay is always one horizontal line.  OCR word baselines for the
    # kanji and digit differ enough that y-first sorting can reverse 東2局.
    selected.sort(key=lambda value: value[1])
    return "".join(value[2] for value in selected)


def read_round_overlay_batch(
    image_paths: Sequence[str | Path],
    evidence_path: str | Path,
    *,
    ocr_reader: Callable[[str | Path], Mapping[str, Any]] = windows_ocr,
) -> list[RoundOverlayReading]:
    sheet, cells = build_round_overlay_ocr_sheet(image_paths, evidence_path)
    payload = ocr_reader(sheet)
    readings = []
    for image_path, cell in zip(image_paths, cells, strict=True):
        raw_text = _cell_text(payload, cell)
        readings.append(
            RoundOverlayReading(
                image=str(image_path),
                label=normalize_round_label(raw_text),
                raw_text=raw_text,
                evidence_image=str(sheet),
            )
        )
    return readings


def read_round_overlays(
    image_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    batch_size: int = 16,
    ocr_reader: Callable[[str | Path], Mapping[str, Any]] = windows_ocr,
) -> list[RoundOverlayReading]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    readings: list[RoundOverlayReading] = []
    for start in range(0, len(image_paths), batch_size):
        batch = image_paths[start : start + batch_size]
        readings.extend(
            read_round_overlay_batch(
                batch,
                target / f"round_ocr_{start // batch_size + 1:04d}.png",
                ocr_reader=ocr_reader,
            )
        )
    return readings
