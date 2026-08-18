"""Diagnostic pilot: for hand_band teacher images with a known count *band*
(e.g. count_13_14_a covers both 13 and 14 exact tiles), try splitting at each
of the band's two candidate exact counts and classifying each resulting tile,
then render an annotated composite per (image, count hypothesis) for human
visual review.

This is diagnostic tooling only. It does not claim automatic accuracy: stage
1 (split succeeded) and stage 3 (classifier returned without raising) are
mechanically checked, but stage 2 (are the split crops actually well-formed
tile patches) and stage 4 (is the predicted tile type actually correct) both
require a human/AI to look at the rendered composite, since hand_band teacher
data has no per-tile identity ground truth to compare against automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.hand_vision import detect_hand_row  # noqa: E402
from mleague_haihu_creator.learned_tile_classifier import (  # noqa: E402
    TileHogColourSvmClassifier,
)
from mleague_haihu_creator.tile_faces import (  # noqa: E402
    detect_row_geometry,
    extend_row_geometry,
    rectify_hand_row,
    split_hand_tiles,
)

MINIMUM_ROW_GEOMETRY_SCORE = 40.0
DEFAULT_MODEL_PATH = REPOSITORY_ROOT / "models" / "hand_tile_hog_colour_svm.joblib"
DEFAULT_TRAINING_ROOT = REPOSITORY_ROOT / "training_data" / "hand_band"
TOP1_CONFIDENCE_THRESHOLD = 0.5

# Band folder name -> (lower count, upper count), matching the two exact
# tile counts collapsed into one hand_band band per CHECKLIST.md.
BAND_COUNTS: dict[str, tuple[int, int]] = {
    "count_13_14": (13, 14),
    "count_10_11": (10, 11),
    "count_7_8": (7, 8),
    "count_4_5": (4, 5),
}

_CODE_TO_NAME: dict[int, str] = {}
for _rank in range(1, 10):
    _CODE_TO_NAME[10 + _rank] = f"{_rank}m"
    _CODE_TO_NAME[20 + _rank] = f"{_rank}p"
    _CODE_TO_NAME[30 + _rank] = f"{_rank}s"
for _rank, _name in enumerate(
    ("east", "south", "west", "north", "haku", "hatsu", "chun"), start=1
):
    _CODE_TO_NAME[40 + _rank] = _name
_CODE_TO_NAME[51] = "0m"
_CODE_TO_NAME[52] = "0p"
_CODE_TO_NAME[53] = "0s"


def code_to_name(code: int) -> str:
    return _CODE_TO_NAME.get(code, f"?{code}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_sample(
    training_root: Path,
    *,
    folders: tuple[str, ...],
    per_folder_cap: int,
) -> list[Path]:
    """Deterministic, fixed-before-review sample: sha256-ascending, capped
    per folder. Folders smaller than the cap are taken in full."""
    selected: list[Path] = []
    for folder_name in folders:
        folder = training_root / folder_name
        if not folder.is_dir():
            continue
        paths = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"),
            key=lambda p: _sha256_file(p),
        )
        selected.extend(paths[:per_folder_cap])
    return selected


@dataclass(frozen=True)
class TileOutcome:
    position: int
    stage1_split_ok: bool
    stage3_classified_ok: bool
    top1_code: int | None
    top1_score: float | None
    stage4_confidence_pass: bool


@dataclass(frozen=True)
class HypothesisOutcome:
    image_path: Path
    band_folder: str
    count_hypothesis: int
    row_geometry_detected: bool
    row_geometry_score: float | None
    split_succeeded: bool
    split_error: str | None
    tiles: tuple[TileOutcome, ...]
    composite_path: Path | None


def _render_composite(
    *,
    rectified: np.ndarray | None,
    tile_crops: list[np.ndarray],
    tile_outcomes: list[TileOutcome],
    header: str,
    output_path: Path,
) -> None:
    cell_w, cell_h = 96, 160
    label_h = 40
    columns = max(len(tile_crops), 1)
    canvas = Image.new(
        "RGB", (cell_w * columns, cell_h + label_h + 24), (32, 32, 32)
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((4, 4), header, fill=(255, 255, 0), font=font)
    for index, crop in enumerate(tile_crops):
        tile_image = Image.fromarray(crop).resize((cell_w - 4, cell_h - 4))
        canvas.paste(tile_image, (index * cell_w + 2, 24 + 2))
        outcome = tile_outcomes[index]
        if outcome.top1_code is not None:
            label = f"{code_to_name(outcome.top1_code)}"
            score_label = f"{outcome.top1_score:.2f}"
        else:
            label = "N/A"
            score_label = ""
        colour = (
            (80, 220, 80)
            if outcome.stage4_confidence_pass
            else (220, 80, 80)
        )
        draw.text((index * cell_w + 4, 24 + cell_h), label, fill=colour, font=font)
        draw.text(
            (index * cell_w + 4, 24 + cell_h + 18), score_label, fill=colour, font=font
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def run_hypothesis(
    *,
    image_path: Path,
    band_folder: str,
    count: int,
    classifier: TileHogColourSvmClassifier,
    composite_dir: Path | None,
) -> HypothesisOutcome:
    with Image.open(image_path) as source:
        rgb = np.asarray(source.convert("RGB"))
    geometry = detect_row_geometry(rgb, expected_tile_counts=(count,))
    geometry_detected = geometry is not None and geometry.score >= MINIMUM_ROW_GEOMETRY_SCORE
    if not geometry_detected:
        return HypothesisOutcome(
            image_path=image_path,
            band_folder=band_folder,
            count_hypothesis=count,
            row_geometry_detected=False,
            row_geometry_score=None if geometry is None else float(geometry.score),
            split_succeeded=False,
            split_error="row_geometry_not_detected",
            tiles=(),
            composite_path=None,
        )
    broad = detect_hand_row(rgb)
    if broad is not None:
        geometry = extend_row_geometry(
            geometry, horizontal_bounds=(broad.box[0], broad.box[2])
        )
    rectified = rectify_hand_row(rgb, geometry)
    try:
        tiles = split_hand_tiles(rectified, count)
    except ValueError as exc:
        return HypothesisOutcome(
            image_path=image_path,
            band_folder=band_folder,
            count_hypothesis=count,
            row_geometry_detected=True,
            row_geometry_score=float(geometry.score),
            split_succeeded=False,
            split_error=str(exc),
            tiles=(),
            composite_path=None,
        )
    split_ok = len(tiles) == count and all(
        tile.size > 0 and tile.shape[0] > 0 and tile.shape[1] > 0 for tile in tiles
    )
    if not split_ok:
        return HypothesisOutcome(
            image_path=image_path,
            band_folder=band_folder,
            count_hypothesis=count,
            row_geometry_detected=True,
            row_geometry_score=float(geometry.score),
            split_succeeded=False,
            split_error=f"unexpected tile count or empty tile: got {len(tiles)}",
            tiles=(),
            composite_path=None,
        )

    tile_outcomes: list[TileOutcome] = []
    for position, tile in enumerate(tiles):
        try:
            predictions = classifier.predict(tile, limit=1)
            classified_ok = bool(predictions)
            top1_code = predictions[0].code if predictions else None
            top1_score = predictions[0].score if predictions else None
        except Exception:  # noqa: BLE001 - record as a diagnostic failure, not a crash
            classified_ok = False
            top1_code = None
            top1_score = None
        confidence_pass = (
            classified_ok
            and top1_score is not None
            and top1_score >= TOP1_CONFIDENCE_THRESHOLD
        )
        tile_outcomes.append(
            TileOutcome(
                position=position,
                stage1_split_ok=True,
                stage3_classified_ok=classified_ok,
                top1_code=top1_code,
                top1_score=top1_score,
                stage4_confidence_pass=confidence_pass,
            )
        )

    composite_path = None
    if composite_dir is not None:
        composite_path = (
            composite_dir
            / f"{image_path.stem}__{band_folder}__n{count}.jpg"
        )
        _render_composite(
            rectified=rectified,
            tile_crops=list(tiles),
            tile_outcomes=tile_outcomes,
            header=f"{image_path.name} | band={band_folder} | n={count}",
            output_path=composite_path,
        )

    return HypothesisOutcome(
        image_path=image_path,
        band_folder=band_folder,
        count_hypothesis=count,
        row_geometry_detected=True,
        row_geometry_score=float(geometry.score),
        split_succeeded=True,
        split_error=None,
        tiles=tuple(tile_outcomes),
        composite_path=composite_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--folder",
        action="append",
        help="hand_band folder name to sample (repeatable); default: all populated bands",
    )
    parser.add_argument("--per-folder-cap", type=int, default=15)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    folders = tuple(args.folder) if args.folder else (
        "count_13_14_a", "count_13_14_b",
        "count_10_11_a", "count_10_11_b",
        "count_7_8_a", "count_7_8_b",
        "count_4_5_a", "count_4_5_b",
    )
    sample_paths = select_sample(
        args.training_root, folders=folders, per_folder_cap=args.per_folder_cap
    )
    classifier = TileHogColourSvmClassifier(args.model)
    composite_dir = args.output_root / "composites"
    results = []
    for path in sample_paths:
        band_folder = path.parent.name
        base_band = band_folder.rsplit("_", 1)[0]
        counts = BAND_COUNTS[base_band]
        for count in counts:
            outcome = run_hypothesis(
                image_path=path,
                band_folder=band_folder,
                count=count,
                classifier=classifier,
                composite_dir=composite_dir,
            )
            results.append(outcome)

    summary_path = args.output_root / "summary.json"
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "schemaVersion": 1,
        "artifactType": "hand_split_classify_diagnostic",
        "diagnosticOnly": True,
        "goalDecisionEligible": False,
        "sampleImageCount": len(sample_paths),
        "hypothesisCount": len(results),
        "top1ConfidenceThreshold": TOP1_CONFIDENCE_THRESHOLD,
        "results": [
            {
                "imagePath": str(r.image_path.resolve().as_posix()),
                "bandFolder": r.band_folder,
                "countHypothesis": r.count_hypothesis,
                "rowGeometryDetected": r.row_geometry_detected,
                "rowGeometryScore": r.row_geometry_score,
                "splitSucceeded": r.split_succeeded,
                "splitError": r.split_error,
                "tileCount": len(r.tiles),
                "tilesClassifiedOk": sum(t.stage3_classified_ok for t in r.tiles),
                "tilesConfidencePass": sum(t.stage4_confidence_pass for t in r.tiles),
                "compositePath": (
                    str(r.composite_path.resolve().as_posix())
                    if r.composite_path
                    else None
                ),
            }
            for r in results
        ],
    }
    summary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "sampleImageCount": len(sample_paths),
        "hypothesisCount": len(results),
        "splitSucceededCount": sum(r.split_succeeded for r in results),
        "summaryPath": str(summary_path.resolve().as_posix()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
