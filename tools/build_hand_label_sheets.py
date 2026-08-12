from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VIDEO_KEY_ORDER = (
    "east1_full_sample",
    "v1",
    "v2",
    "kakan",
    "daiminkan",
    "ankan",
)
CSV_COLUMNS = (
    "observationRef",
    "videoKey",
    "sourceSamplingMethod",
    "representativeSourceFrame",
    "visibleTileCount",
    "positionTiles",
    "splitValid",
)
GRID_COLUMNS = 5
GRID_ROWS = 5
CELLS_PER_SHEET = GRID_COLUMNS * GRID_ROWS
CELL_WIDTH = 640
CELL_HEIGHT = 360
IMAGE_AREA_HEIGHT = 300
LABEL_BAND_HEIGHT = CELL_HEIGHT - IMAGE_AREA_HEIGHT
SHEET_SIZE = (GRID_COLUMNS * CELL_WIDTH, GRID_ROWS * CELL_HEIGHT)


@dataclass(frozen=True)
class LabelRow:
    observation_ref: str
    video_key: str
    source_sampling_method: str
    representative_source_frame: Path

    def as_csv_row(self) -> dict[str, str]:
        return {
            "observationRef": self.observation_ref,
            "videoKey": self.video_key,
            "sourceSamplingMethod": self.source_sampling_method,
            "representativeSourceFrame": str(self.representative_source_frame),
            "visibleTileCount": "",
            "positionTiles": "",
            "splitValid": "",
        }


def _read_json_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _expected_observation_ref(video_key: str, number: int) -> str:
    kind = "keyframe" if video_key == "east1_full_sample" else "hand-shot"
    return f"{video_key}_{kind}-{number:04d}"


def _require_string(value: object, *, field: str, path: Path) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string: {path}")
    return value


def load_label_rows(material_root: Path) -> tuple[list[LabelRow], dict[str, object]]:
    summary_path = material_root / "summary.json"
    summary = _read_json_object(summary_path)
    per_video = summary.get("perVideo")
    if not isinstance(per_video, dict):
        raise ValueError(f"perVideo must be an object: {summary_path}")
    if tuple(per_video) != VIDEO_KEY_ORDER:
        raise ValueError(
            "perVideo keys must use the fixed order "
            f"{VIDEO_KEY_ORDER}: found {tuple(per_video)}"
        )

    rows: list[LabelRow] = []
    expected_label_paths: set[Path] = set()
    for video_key in VIDEO_KEY_ORDER:
        video_summary = per_video[video_key]
        if not isinstance(video_summary, dict):
            raise ValueError(f"perVideo.{video_key} must be an object")
        shot_count = video_summary.get("shotCount")
        if not isinstance(shot_count, int) or isinstance(shot_count, bool) or shot_count < 0:
            raise ValueError(f"perVideo.{video_key}.shotCount must be a non-negative integer")

        for number in range(1, shot_count + 1):
            expected_ref = _expected_observation_ref(video_key, number)
            label_path = material_root / video_key / expected_ref / "label.json"
            expected_label_paths.add(label_path.resolve())
            label = _read_json_object(label_path)

            observation_ref = _require_string(
                label.get("observationRef"), field="observationRef", path=label_path
            )
            if observation_ref != expected_ref:
                raise ValueError(
                    f"observationRef does not match summary sequence: "
                    f"{observation_ref!r} != {expected_ref!r}"
                )
            label_video_key = _require_string(
                label.get("videoKey"), field="videoKey", path=label_path
            )
            if label_video_key != video_key:
                raise ValueError(
                    f"videoKey does not match parent summary key: "
                    f"{label_video_key!r} != {video_key!r}"
                )
            sampling_method = _require_string(
                label.get("sourceSamplingMethod"),
                field="sourceSamplingMethod",
                path=label_path,
            )
            source_frames = label.get("sourceFrames")
            if not isinstance(source_frames, list) or not source_frames:
                raise ValueError(f"sourceFrames must be a non-empty list: {label_path}")
            representative = Path(
                _require_string(
                    source_frames[0], field="sourceFrames[0]", path=label_path
                )
            )
            if not representative.is_file():
                raise FileNotFoundError(
                    f"representative source frame does not exist: {representative}"
                )
            rows.append(
                LabelRow(
                    observation_ref=observation_ref,
                    video_key=video_key,
                    source_sampling_method=sampling_method,
                    representative_source_frame=representative,
                )
            )

    total_shot_count = summary.get("totalShotCount")
    total_label_count = summary.get("totalLabelFileCount")
    if total_shot_count != len(rows):
        raise RuntimeError(
            f"summary totalShotCount does not match loaded labels: "
            f"{total_shot_count!r} != {len(rows)}"
        )
    if total_label_count != len(rows):
        raise RuntimeError(
            f"summary totalLabelFileCount does not match loaded labels: "
            f"{total_label_count!r} != {len(rows)}"
        )

    actual_label_paths = {path.resolve() for path in material_root.glob("*/*/label.json")}
    if actual_label_paths != expected_label_paths:
        missing = sorted(str(path) for path in expected_label_paths - actual_label_paths)
        unexpected = sorted(str(path) for path in actual_label_paths - expected_label_paths)
        raise RuntimeError(
            "label files do not exactly match summary: "
            f"missing={missing}, unexpected={unexpected}"
        )
    return rows, summary


def write_labels_csv(rows: Sequence[LabelRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(row.as_csv_row() for row in rows)
    temporary.replace(output_path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", 24)
    except OSError:
        return ImageFont.load_default()


def generate_contact_sheet(rows: Sequence[LabelRow], output_path: Path) -> int:
    cell_count = len(rows)
    if not 1 <= cell_count <= CELLS_PER_SHEET:
        raise ValueError(
            f"a contact sheet must contain 1..{CELLS_PER_SHEET} cells: {cell_count}"
        )

    canvas = Image.new("RGB", SHEET_SIZE, "black")
    draw = ImageDraw.Draw(canvas)
    font = _load_font()
    for index, row in enumerate(rows):
        grid_row, grid_column = divmod(index, GRID_COLUMNS)
        cell_x = grid_column * CELL_WIDTH
        cell_y = grid_row * CELL_HEIGHT
        with Image.open(row.representative_source_frame) as source:
            image = source.convert("RGB")
            image.thumbnail((CELL_WIDTH, IMAGE_AREA_HEIGHT), Image.Resampling.LANCZOS)
            image_x = cell_x + (CELL_WIDTH - image.width) // 2
            image_y = cell_y + (IMAGE_AREA_HEIGHT - image.height) // 2
            canvas.paste(image, (image_x, image_y))

        text_box = draw.textbbox((0, 0), row.observation_ref, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        text_x = cell_x + (CELL_WIDTH - text_width) // 2
        text_y = (
            cell_y
            + IMAGE_AREA_HEIGHT
            + (LABEL_BAND_HEIGHT - text_height) // 2
            - text_box[1]
        )
        draw.text((text_x, text_y), row.observation_ref, fill="white", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    canvas.save(temporary, format="JPEG", quality=95)
    temporary.replace(output_path)
    print(f"{output_path}: {cell_count} cells")
    return cell_count


def build_hand_label_sheets(material_root: Path) -> dict[str, object]:
    rows, summary = load_label_rows(material_root)
    csv_path = material_root / "labels.csv"
    write_labels_csv(rows, csv_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        csv_data_row_count = sum(1 for _ in csv.DictReader(stream))
    if csv_data_row_count != summary["totalShotCount"]:
        raise RuntimeError(
            "CSV data row count does not match summary totalShotCount: "
            f"{csv_data_row_count} != {summary['totalShotCount']}"
        )

    output_dir = material_root / "contact_sheets"
    expected_sheet_count = math.ceil(len(rows) / CELLS_PER_SHEET)
    expected_names = {
        f"contact_sheet_{number:03d}.jpg"
        for number in range(1, expected_sheet_count + 1)
    }
    if output_dir.exists():
        unexpected_names = {
            path.name for path in output_dir.glob("contact_sheet_*.jpg")
        } - expected_names
        if unexpected_names:
            raise RuntimeError(
                f"unexpected existing contact sheets: {sorted(unexpected_names)}"
            )

    sheet_cell_counts: list[int] = []
    for offset in range(0, len(rows), CELLS_PER_SHEET):
        sheet_number = len(sheet_cell_counts) + 1
        sheet_rows = rows[offset : offset + CELLS_PER_SHEET]
        sheet_cell_counts.append(
            generate_contact_sheet(
                sheet_rows,
                output_dir / f"contact_sheet_{sheet_number:03d}.jpg",
            )
        )

    actual_names = {
        path.name for path in output_dir.glob("contact_sheet_*.jpg")
    }
    if actual_names != expected_names:
        raise RuntimeError(
            "generated contact sheets do not match expected names: "
            f"expected={sorted(expected_names)}, actual={sorted(actual_names)}"
        )
    if sum(sheet_cell_counts) != summary["totalShotCount"]:
        raise RuntimeError(
            "contact sheet cell count does not match summary totalShotCount: "
            f"{sum(sheet_cell_counts)} != {summary['totalShotCount']}"
        )
    result: dict[str, object] = {
        "labelRowCount": len(rows),
        "sheetCount": len(sheet_cell_counts),
        "sheetCellCounts": sheet_cell_counts,
    }
    evidence = {
        "schemaVersion": 1,
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
        "sourceSummary": {
            "path": str(material_root / "summary.json"),
            "sha256": _sha256(material_root / "summary.json"),
            "totalShotCount": summary["totalShotCount"],
            "totalLabelFileCount": summary["totalLabelFileCount"],
        },
        "labelsCsv": {
            "path": str(csv_path),
            "sha256": _sha256(csv_path),
            "dataRowCount": csv_data_row_count,
            "encoding": "utf-8-sig",
            "columns": list(CSV_COLUMNS),
        },
        "contactSheets": {
            "directory": str(output_dir),
            "sheetCount": len(sheet_cell_counts),
            "cellCounts": sheet_cell_counts,
            "files": [
                {
                    "path": str(output_dir / name),
                    "sha256": _sha256(output_dir / name),
                }
                for name in sorted(expected_names)
            ],
        },
    }
    _write_json(material_root / "sheets_summary.json", evidence)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--material-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_label_material",
    )
    args = parser.parse_args()
    result = build_hand_label_sheets(args.material_root.resolve())
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
