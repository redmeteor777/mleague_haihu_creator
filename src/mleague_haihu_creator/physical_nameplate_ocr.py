from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence
import unicodedata

import cv2
import numpy as np
from PIL import Image

from .participant_panel import windows_ocr
from .player_panel import NormalizedBox, extract_normalized_patch


_TEXT_RUN = re.compile(r"[0-9A-Za-z一-龯々〆ヵヶぁ-んァ-ヴー]+")


@dataclass(frozen=True)
class PhysicalNameplateReading:
    player: str | None
    status: str
    score: float
    margin: float
    raw_texts: tuple[str, ...]
    evidence_images: tuple[str, ...]
    candidates: tuple[tuple[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "player": self.player,
            "status": self.status,
            "score": round(self.score, 6),
            "margin": round(self.margin, 6),
            "rawTexts": list(self.raw_texts),
            "evidenceImages": list(self.evidence_images),
            "candidates": [
                {"player": player, "score": round(score, 6)}
                for player, score in self.candidates
            ],
            "method": "rectified_physical_nameplate_ocr_four_choice",
            "manualLabelsUsed": False,
        }


def _text_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    return "".join(_TEXT_RUN.findall(normalized)).casefold()


def candidate_name_similarity(observed: str, player: str) -> float:
    """Compare noisy OCR with one of the four already resolved player names."""

    observed_key = _text_key(observed)
    player_key = _text_key(player)
    if not observed_key or not player_key:
        return 0.0
    if player_key in observed_key:
        return 1.0
    lengths = range(max(1, len(player_key) - 2), len(player_key) + 3)
    windows = [
        observed_key[start : start + length]
        for length in lengths
        for start in range(max(1, len(observed_key) - length + 1))
        if observed_key[start : start + length]
    ]
    return max(
        SequenceMatcher(None, player_key, value).ratio() for value in windows
    )


def _rotate_and_normalize(patch: np.ndarray, angle: float) -> np.ndarray:
    height, width = patch.shape[:2]
    diagonal = int(np.ceil(np.hypot(width, height)))
    canvas = np.zeros((diagonal, diagonal, 3), dtype=np.uint8)
    left = (diagonal - width) // 2
    top = (diagonal - height) // 2
    canvas[top : top + height, left : left + width] = patch
    matrix = cv2.getRotationMatrix2D(
        (diagonal / 2.0, diagonal / 2.0), angle, 1.0
    )
    rotated = cv2.warpAffine(
        canvas,
        matrix,
        (diagonal, diagonal),
        flags=cv2.INTER_CUBIC,
        borderValue=(0, 0, 0),
    )
    gray = cv2.cvtColor(rotated, cv2.COLOR_RGB2GRAY)
    nonzero = cv2.findNonZero((gray > 6).astype(np.uint8))
    if nonzero is not None:
        x, y, w, h = cv2.boundingRect(nonzero)
        rotated = rotated[y : y + h, x : x + w]
    scale = min(4.0, max(1.0, 1400.0 / max(rotated.shape[1], 1)))
    return cv2.resize(
        rotated,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_LANCZOS4,
    )


def rectify_nameplate_quadrilateral(
    rgb: np.ndarray,
    quadrilateral: Sequence[tuple[float, float]],
    *,
    output_size: tuple[int, int] = (1400, 260),
) -> np.ndarray:
    """Perspective-normalize the fixed physical rail/nameplate plane."""

    if len(quadrilateral) != 4:
        raise ValueError("nameplate quadrilateral requires four points")
    height, width = rgb.shape[:2]
    source = np.asarray(
        [(x * width, y * height) for x, y in quadrilateral],
        dtype=np.float32,
    )
    target_width, target_height = output_size
    target = np.asarray(
        [
            (0, 0),
            (target_width - 1, 0),
            (target_width - 1, target_height - 1),
            (0, target_height - 1),
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(
        rgb,
        matrix,
        (target_width, target_height),
        flags=cv2.INTER_CUBIC,
        borderValue=(0, 0, 0),
    )
def build_physical_nameplate_ocr_variants(
    rgb: np.ndarray,
    output_dir: str | Path,
    *,
    evidence_stem: str,
    roi: NormalizedBox,
    quadrilateral: Sequence[tuple[float, float]] | None = None,
    angles: Sequence[float] = (-15.0,),
    include_monochrome: bool = False,
) -> list[Path]:
    """Write deterministic deskew candidates for a slanted physical plate."""

    patch = (
        rectify_nameplate_quadrilateral(rgb, quadrilateral)
        if quadrilateral is not None
        else extract_normalized_patch(rgb, roi)
    )
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for angle in angles:
        normalized = _rotate_and_normalize(patch, angle)
        angle_key = f"{angle:+05.1f}".replace(".", "p")
        color_path = target / f"{evidence_stem}_a{angle_key}_color.png"
        Image.fromarray(normalized).save(color_path)
        paths.append(color_path)

        if include_monochrome:
            gray = cv2.cvtColor(normalized, cv2.COLOR_RGB2GRAY)
            contrast = cv2.createCLAHE(
                clipLimit=2.5, tileGridSize=(12, 4)
            ).apply(gray)
            mono = cv2.cvtColor(contrast, cv2.COLOR_GRAY2RGB)
            mono_path = target / f"{evidence_stem}_a{angle_key}_mono.png"
            Image.fromarray(mono).save(mono_path)
            paths.append(mono_path)
    return paths


def read_physical_nameplate(
    rgb: np.ndarray,
    output_dir: str | Path,
    *,
    evidence_stem: str,
    roi: NormalizedBox,
    quadrilateral: Sequence[tuple[float, float]] | None = None,
    players: Sequence[str],
    minimum_score: float = 0.60,
    minimum_margin: float = 0.12,
    ocr_reader: Callable[[str | Path], Mapping[str, Any]] = windows_ocr,
) -> PhysicalNameplateReading:
    if len(players) != 4 or len(set(players)) != 4:
        raise ValueError("exactly four unique player candidates are required")
    evidence = build_physical_nameplate_ocr_variants(
        rgb,
        output_dir,
        evidence_stem=evidence_stem,
        roi=roi,
        quadrilateral=quadrilateral,
    )
    texts = tuple(str(ocr_reader(path).get("text", "")) for path in evidence)
    ranked = sorted(
        (
            (
                player,
                max(candidate_name_similarity(text, player) for text in texts),
            )
            for player in players
        ),
        key=lambda value: (-value[1], value[0]),
    )
    best_player, best_score = ranked[0]
    margin = best_score - ranked[1][1]
    resolved = best_score >= minimum_score and margin >= minimum_margin
    return PhysicalNameplateReading(
        player=best_player if resolved else None,
        status="resolved" if resolved else "unresolved",
        score=best_score,
        margin=margin,
        raw_texts=texts,
        evidence_images=tuple(str(path) for path in evidence),
        candidates=tuple(ranked),
    )
