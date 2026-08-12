from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"catalog has no header: {path}")
        return list(reader.fieldnames), list(reader)


def merge_catalog(
    existing_path: Path,
    incoming_path: Path,
    output_path: Path,
    *,
    mark_incoming_generated: bool,
) -> int:
    fields, existing = _read(existing_path)
    incoming_fields, incoming = _read(incoming_path)
    if fields != incoming_fields:
        raise ValueError("catalog columns differ")
    existing_ids = {row["game_id"] for row in existing}
    existing_files = {row["video_filename"] for row in existing}
    if existing_ids & {row["game_id"] for row in incoming}:
        raise ValueError("incoming game_id already exists")
    if existing_files & {row["video_filename"] for row in incoming}:
        raise ValueError("incoming video_filename already exists")
    if mark_incoming_generated:
        for row in incoming:
            row["training_data_generated"] = "true"
    rows = [*existing, *incoming]
    if len({row["game_id"] for row in rows}) != len(rows):
        raise ValueError("merged game_id is not unique")
    if len({row["video_filename"] for row in rows}) != len(rows):
        raise ValueError("merged video_filename is not unique")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output_path)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("existing", type=Path)
    parser.add_argument("incoming", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mark-incoming-generated", action="store_true")
    args = parser.parse_args()
    count = merge_catalog(
        args.existing,
        args.incoming,
        args.output,
        mark_incoming_generated=args.mark_incoming_generated,
    )
    print(f"wrote {count} catalog rows: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
