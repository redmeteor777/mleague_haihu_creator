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


def reject_remaining_unclassified(root: Path, queue: Path) -> dict[str, int]:
    files = sorted(
        path for path in (root / "unclassified").glob("*.png") if path.is_file()
    )
    manifest = {
        Path(record["path"]).name: record
        for record in _read_jsonl(root / "manifest.jsonl")
    }
    missing = [path.name for path in files if path.name not in manifest]
    if missing:
        raise ValueError(
            f"{len(missing)} unclassified files are absent from manifest"
        )

    moves = []
    for source in files:
        target = root / "reject" / source.name
        if target.exists():
            raise FileExistsError(target)
        moves.append((source, target))
    for source, target in moves:
        source.replace(target)

    rejected = [
        {
            **manifest[source.name],
            "manualReviewRequired": False,
            "excludedFromTrainingCandidate": True,
            "disposition": "reject",
            "dispositionSource": "user_review",
            "rejectionPath": (
                Path("reject") / source.name
            ).as_posix(),
        }
        for source, _ in moves
    ]
    output = queue / "rejected_unclassified_after_review.jsonl"
    prior = _read_jsonl(output) if output.exists() else []
    _write_jsonl(output, [*prior, *rejected])

    summary_path = queue / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["counts"]["leftUnclassified"] = 0
    summary["counts"]["unclassifiedRemaining"] = 0
    summary["counts"]["rejectedAfterReview_unclassified"] = (
        len(prior) + len(rejected)
    )
    summary["rejectedAfterReviewManifest_unclassified"] = output.name
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "movedToReject": len(rejected),
        "unclassifiedRemaining": sum(
            1 for path in (root / "unclassified").glob("*.png") if path.is_file()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("queue", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            reject_remaining_unclassified(args.root, args.queue),
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
