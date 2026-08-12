from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    temporary.replace(path)


def reject_remaining_band(
    root: Path,
    queue: Path,
    *,
    band: str,
) -> dict[str, Any]:
    band_root = queue / band
    files = sorted(path for path in band_root.rglob("*.png") if path.is_file())
    names = {path.name for path in files}
    if len(names) != len(files):
        raise ValueError("review band contains duplicate filenames")

    predictions_path = queue / "predictions.jsonl"
    predictions = _read_jsonl(predictions_path)
    band_predictions = [
        record
        for record in predictions
        if record["confidenceBand"] == band
    ]
    selected = [
        record
        for record in band_predictions
        if Path(record["reviewPath"]).name in names
    ]
    selected_names = {Path(record["reviewPath"]).name for record in selected}
    if selected_names != names:
        missing = sorted(names - selected_names)
        raise ValueError(
            f"{len(missing)} review files are absent from predictions manifest"
        )

    moves = []
    for source in files:
        target = root / "reject" / source.name
        if target.exists():
            raise FileExistsError(target)
        moves.append((source, target))

    for source, target in moves:
        source.replace(target)

    classified_locations = {}
    for directory in (root / "classified" / "full").iterdir():
        if not directory.is_dir():
            continue
        for path in directory.glob("*.png"):
            classified_locations[path.name] = (directory.name, path)
    already_classified = [
        record
        for record in band_predictions
        if Path(record["reviewPath"]).name not in names
        and Path(record["reviewPath"]).name in classified_locations
    ]
    unresolved = [
        record
        for record in band_predictions
        if Path(record["reviewPath"]).name not in names
        and Path(record["reviewPath"]).name not in classified_locations
    ]
    if unresolved:
        raise FileNotFoundError(
            f"{len(unresolved)} band records have no review or classified file"
        )

    retained = [
        record
        for record in predictions
        if record["confidenceBand"] != band
    ]
    rejected = [
        {
            **record,
            "excludedFromTrainingCandidate": True,
            "manualReviewRequired": False,
            "disposition": "reject",
            "dispositionSource": "user_review",
            "rejectionPath": (
                Path("reject") / Path(record["reviewPath"]).name
            ).as_posix(),
        }
        for record in selected
    ]
    classified = []
    for record in already_classified:
        name = Path(record["reviewPath"]).name
        actual_label, path = classified_locations[name]
        classified.append(
            {
                **record,
                "manualReviewRequired": False,
                "disposition": "classified",
                "dispositionSource": "user_review",
                "actualTile": actual_label,
                "classifiedPath": str(path.relative_to(root)).replace(
                    "\\", "/"
                ),
            }
        )
    rejected_path = queue / f"rejected_{band}_after_review.jsonl"
    prior_rejected = _read_jsonl(rejected_path) if rejected_path.exists() else []
    classified_path = queue / f"classified_{band}_after_review.jsonl"
    prior_classified = (
        _read_jsonl(classified_path) if classified_path.exists() else []
    )
    _write_jsonl(predictions_path, retained)
    _write_jsonl(rejected_path, [*prior_rejected, *rejected])
    _write_jsonl(classified_path, [*prior_classified, *classified])

    summary_path = queue / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["counts"][band] = 0
    summary["counts"]["reviewCandidates"] = len(retained)
    summary["counts"][f"rejectedAfterReview_{band}"] = (
        len(prior_rejected) + len(rejected)
    )
    summary["counts"][f"classifiedAfterReview_{band}"] = (
        len(prior_classified) + len(classified)
    )
    summary[f"rejectedAfterReviewManifest_{band}"] = (
        f"rejected_{band}_after_review.jsonl"
    )
    summary[f"classifiedAfterReviewManifest_{band}"] = (
        f"classified_{band}_after_review.jsonl"
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for directory in sorted(
        (path for path in band_root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        if not any(directory.iterdir()):
            directory.rmdir()

    return {
        "band": band,
        "movedToReject": len(rejected),
        "alreadyClassified": len(classified),
        "reviewCandidatesRemaining": len(retained),
        "bandImagesRemaining": sum(
            1 for path in band_root.rglob("*.png") if path.is_file()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--band", default="ge070")
    args = parser.parse_args()
    print(
        json.dumps(
            reject_remaining_band(args.root, args.queue, band=args.band),
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
