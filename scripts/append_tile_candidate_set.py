from __future__ import annotations

import argparse
import filecmp
import json
from pathlib import Path
import shutil
from typing import Any


ASSET_KEYS = ("path", "contextFrame", "contextRow")
POLICY_KEYS = (
    "intervalSeconds",
    "outputWidth",
    "duplicateWindowSeconds",
    "maximumPerceptualHashDistance",
    "maximumCandidatesPerTimestamp",
    "lateralCropFraction",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_candidate_set(root: Path, source: Path) -> dict[str, Any]:
    root_manifest_path = root / "manifest.jsonl"
    source_manifest_path = source / "manifest.jsonl"
    root_summary_path = root / "summary.json"
    source_summary_path = source / "summary.json"
    for path in (
        root_manifest_path,
        source_manifest_path,
        root_summary_path,
        source_summary_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    existing = _read_jsonl(root_manifest_path)
    incoming = _read_jsonl(source_manifest_path)
    existing_ids = {str(record["candidateId"]) for record in existing}
    incoming_ids = {str(record["candidateId"]) for record in incoming}
    if len(incoming_ids) != len(incoming):
        raise ValueError("incoming manifest contains duplicate candidate IDs")
    overlap = existing_ids & incoming_ids
    if overlap:
        raise ValueError(f"candidate IDs already exist: {len(overlap)}")

    root_summary = json.loads(root_summary_path.read_text(encoding="utf-8-sig"))
    source_summary = json.loads(
        source_summary_path.read_text(encoding="utf-8-sig")
    )
    for key in POLICY_KEYS:
        left = root_summary["selectionPolicy"].get(key)
        right = source_summary["selectionPolicy"].get(key)
        if left != right:
            raise ValueError(f"selection policy differs for {key}: {left} != {right}")

    assets: dict[Path, Path] = {}
    reused_assets: set[Path] = set()
    for record in incoming:
        for key in ASSET_KEYS:
            relative_value = record.get(key)
            if not relative_value:
                continue
            relative = Path(str(relative_value))
            source_path = source / relative
            target_path = root / relative
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            if target_path.exists():
                if not target_path.is_file() or not filecmp.cmp(
                    source_path,
                    target_path,
                    shallow=False,
                ):
                    raise FileExistsError(target_path)
                reused_assets.add(target_path)
                continue
            assets[source_path] = target_path

    merged_summary = dict(root_summary)
    merged_counts = dict(root_summary["counts"])
    for key, value in source_summary["counts"].items():
        if key == "sourceVideos":
            continue
        if isinstance(value, int) and isinstance(merged_counts.get(key), int):
            merged_counts[key] += value
        elif key not in merged_counts:
            merged_counts[key] = value
    merged_sources = [
        *root_summary.get("sources", []),
        *source_summary.get("sources", []),
    ]
    merged_counts["sourceVideos"] = len(
        {str(value["sourceVideo"]) for value in merged_sources}
    )
    merged_summary["counts"] = merged_counts
    merged_summary["sources"] = merged_sources
    merged_summary["mergedFrom"] = [
        *root_summary.get("mergedFrom", []),
        str(source.resolve()),
    ]

    copied: list[Path] = []
    manifest_backup = root / ".manifest.append.backup"
    summary_backup = root / ".summary.append.backup"
    try:
        for source_path, target_path in assets.items():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
            copied.append(target_path)

        manifest_temp = root / ".manifest.append.tmp"
        summary_temp = root / ".summary.append.tmp"
        with manifest_temp.open("w", encoding="utf-8", newline="\n") as handle:
            for record in (*existing, *incoming):
                handle.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        summary_temp.write_text(
            json.dumps(merged_summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        shutil.copy2(root_manifest_path, manifest_backup)
        shutil.copy2(root_summary_path, summary_backup)
        manifest_temp.replace(root_manifest_path)
        summary_temp.replace(root_summary_path)
    except Exception:
        if manifest_backup.exists():
            manifest_backup.replace(root_manifest_path)
        if summary_backup.exists():
            summary_backup.replace(root_summary_path)
        for target in reversed(copied):
            target.unlink(missing_ok=True)
        (root / ".manifest.append.tmp").unlink(missing_ok=True)
        (root / ".summary.append.tmp").unlink(missing_ok=True)
        raise

    manifest_backup.unlink(missing_ok=True)
    summary_backup.unlink(missing_ok=True)
    shutil.rmtree(source)
    return {
        "existingCandidates": len(existing),
        "appendedCandidates": len(incoming),
        "totalCandidates": len(existing) + len(incoming),
        "copiedAssets": len(assets),
        "reusedIdenticalAssets": len(reused_assets),
        "sourceVideos": merged_counts["sourceVideos"],
        "stagingRemoved": not source.exists(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            append_candidate_set(args.root, args.source),
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
