from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil


def flatten_review_snapshots(source_root: Path, output_dir: Path) -> int:
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for pair_dir in sorted(source_root.glob("frame_*"), key=lambda path: path.name):
        record_path = pair_dir / "record.json"
        if not record_path.is_file():
            raise FileNotFoundError(record_path)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if not bool(record["gateDecision"]["accepted"]):
            continue
        source = pair_dir / "snapshot.jpg"
        if not source.is_file():
            raise FileNotFoundError(source)
        target = output_dir / f"{pair_dir.name}.jpg"
        if target.exists():
            raise FileExistsError(target)
        shutil.copy2(source, target)
        rows.append(
            {
                "snapshot": target.name,
                "sourcePairDirectory": pair_dir.resolve().as_posix(),
                "sourceSnapshot": source.resolve().as_posix(),
            }
        )

    with (output_dir / "index.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "snapshot",
                "sourcePairDirectory",
                "sourceSnapshot",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    count = flatten_review_snapshots(args.source_root, args.output_dir)
    print(f"copied {count} snapshots to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
