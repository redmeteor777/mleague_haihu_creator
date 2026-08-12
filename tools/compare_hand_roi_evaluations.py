from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


CATEGORIES = (
    "both_success",
    "both_failure",
    "previous_failure_current_success",
    "previous_success_current_failure",
)


def _load_records(path: Path) -> dict[str, dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"records is missing: {path}")
    result: dict[str, dict[str, object]] = {}
    for record in records:
        key = str(record["sourceSha256"])
        if key in result:
            raise ValueError(f"duplicate sourceSha256 in {path}: {key}")
        result[key] = record
    return result


def _category(previous: bool, current: bool) -> str:
    if previous and current:
        return "both_success"
    if not previous and not current:
        return "both_failure"
    if not previous and current:
        return "previous_failure_current_success"
    return "previous_success_current_failure"


def _panel(path: Path | None, *, width: int = 480, height: int = 270) -> Image.Image:
    panel = Image.new("RGB", (width, height), "black")
    if path is None or not path.is_file():
        ImageDraw.Draw(panel).text((12, 12), "NO ROI", fill="white")
        return panel
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        panel.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    return panel


def _comparison_image(
    previous: dict[str, object], current: dict[str, object]
) -> Image.Image:
    header_height = 42
    cell_width, cell_height = 480, 270
    canvas = Image.new(
        "RGB", (cell_width * 3, header_height + cell_height), "black"
    )
    source = Path(str(current["sourceImage"]))
    previous_roi = (
        Path(str(previous["roiImage"])) if previous.get("roiImage") else None
    )
    current_roi = (
        Path(str(current["roiImage"])) if current.get("roiImage") else None
    )
    for index, path in enumerate((source, previous_roi, current_roi)):
        canvas.paste(_panel(path), (index * cell_width, header_height))
    draw = ImageDraw.Draw(canvas)
    labels = (
        f"SOURCE label={current['labelBand']}",
        f"PREVIOUS -> {previous.get('inferredBand') or 'no_roi'}",
        f"CURRENT -> {current.get('inferredBand') or 'no_roi'}",
    )
    for index, label in enumerate(labels):
        draw.text((index * cell_width + 8, 12), label, fill="white")
    return canvas


def _contact_sheet(paths: list[Path], output_path: Path, *, columns: int = 4) -> None:
    thumb_width, thumb_height = 480, 104
    rows = max(1, (len(paths) + columns - 1) // columns)
    sheet = Image.new("RGB", (thumb_width * columns, thumb_height * rows), "black")
    for index, path in enumerate(paths):
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
            x = (index % columns) * thumb_width + (thumb_width - image.width) // 2
            y = (index // columns) * thumb_height + (thumb_height - image.height) // 2
            sheet.paste(image, (x, y))
    sheet.save(output_path, quality=90)


def compare(*, previous_path: Path, current_path: Path, output_root: Path) -> dict[str, object]:
    previous = _load_records(previous_path)
    current = _load_records(current_path)
    if set(previous) != set(current):
        missing_previous = sorted(set(current) - set(previous))
        missing_current = sorted(set(previous) - set(current))
        raise ValueError(
            "evaluation populations differ: "
            f"missingPrevious={len(missing_previous)}, missingCurrent={len(missing_current)}"
        )
    for category in CATEGORIES:
        folder = output_root / category
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError(f"output category is not empty: {folder}")

    records: list[dict[str, object]] = []
    counts = {category: 0 for category in CATEGORIES}
    comparison_paths = {category: [] for category in CATEGORIES}
    for key in sorted(current):
        old = previous[key]
        new = current[key]
        old_success = bool(old["bandMatched"])
        new_success = bool(new["bandMatched"])
        category = _category(old_success, new_success)
        counts[category] += 1
        source = Path(str(new["sourceImage"]))
        destination = output_root / category / f"{source.stem}.jpg"
        _comparison_image(old, new).save(destination, quality=90)
        comparison_paths[category].append(destination)
        records.append(
            {
                "sourceSha256": key,
                "sourceImage": source.resolve().as_posix(),
                "labelBand": new["labelBand"],
                "previousBandMatched": old_success,
                "currentBandMatched": new_success,
                "category": category,
                "comparisonImage": destination.resolve().as_posix(),
            }
        )
    contact_sheets: dict[str, str] = {}
    for category, paths in comparison_paths.items():
        sheet_path = output_root / f"{category}_contact_sheet.jpg"
        _contact_sheet(paths, sheet_path)
        contact_sheets[category] = sheet_path.resolve().as_posix()

    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hand_roi_evaluation_comparison",
        "manualLabelsUsed": False,
        "automaticOutputManuallyModified": False,
        "groundTruthCreatedByHuman": True,
        "sampleSelectionModifiedAfterReview": False,
        "evaluationSamplesUsedForTraining": True,
        "successCriterion": "bandMatched from each input evaluation",
        "previousEvaluation": previous_path.resolve().as_posix(),
        "currentEvaluation": current_path.resolve().as_posix(),
        "totalCount": len(records),
        "counts": counts,
        "contactSheets": contact_sheets,
        "records": records,
        "limitations": [
            "bandMatched uses the provisional fixed tile-aspect conversion",
            "the comparison folders are diagnostic and do not establish production accuracy",
        ],
    }
    (output_root / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        previous_path=args.previous.resolve(),
        current_path=args.current.resolve(),
        output_root=args.output_root.resolve(),
    )
    print(json.dumps({"totalCount": result["totalCount"], "counts": result["counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
