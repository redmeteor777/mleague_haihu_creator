from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path, PureWindowsPath


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OBS_ROOT = Path(r"D:\OBS\M")

ROOT_VIDEO_NAMES = (
    "2026-07-12 16-28-57.mp4",
    "2026-07-12 16-56-48.mp4",
    "加カンあり2026-07-13 22-33-44.mp4",
    "大ミンカンあり2026-07-13 22-07-42.mp4",
    "暗カンあり2026-07-13 22-22-42.mp4",
    "通しサンプル2026-07-14 20-34-40.mp4",
)
THROUGH_SAMPLE_NAME = "通しサンプル2026-07-14 20-34-40.mp4"
SOURCE_PREFIXES = (
    "east1_full_sample",
    "v1_",
    "v2_",
    "kakan_",
    "daiminkan_",
    "ankan_",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SOURCE_DIRECTORIES = (
    "tmp/full_sample",
    "tmp/automatic_evaluation_20260726",
    "tmp/phase1",
    "tmp/call_samples",
    "tmp/kan_audit",
    "tmp/hand001_diagnostic",
    "tmp/hand_label_material/east1_full_sample",
    "tmp/hand_label_material/v1",
    "tmp/hand_label_material/v2",
    "tmp/hand_label_material/kakan",
    "tmp/hand_label_material/daiminkan",
    "tmp/hand_label_material/ankan",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_basename(value: object) -> str:
    return PureWindowsPath(str(value or "").replace("/", "\\")).name


def _is_prefixed_sample(path: Path) -> bool:
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return False
    lowered = path.name.lower()
    return any(lowered.startswith(prefix.lower()) for prefix in SOURCE_PREFIXES)


def _load_tile_candidate_targets(manifest: Path) -> tuple[set[str], set[str], int]:
    candidate_ids: set[str] = set()
    group_ids: set[str] = set()
    removed_records = 0
    if not manifest.is_file():
        return candidate_ids, group_ids, removed_records
    targets = set(ROOT_VIDEO_NAMES)
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if _source_basename(record.get("sourceVideo")) not in targets:
            continue
        removed_records += 1
        if record.get("candidateId"):
            candidate_ids.add(str(record["candidateId"]))
        if record.get("groupId"):
            group_ids.add(str(record["groupId"]))
    return candidate_ids, group_ids, removed_records


def _filter_jsonl(path: Path, candidate_ids: set[str], apply: bool) -> int:
    if not path.is_file():
        return 0
    kept: list[str] = []
    removed = 0
    targets = set(ROOT_VIDEO_NAMES)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        candidate_id = str(record.get("candidateId") or "")
        source_name = _source_basename(record.get("sourceVideo"))
        if candidate_id in candidate_ids or source_name in targets:
            removed += 1
        else:
            kept.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    if apply and removed:
        path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return removed


def _filter_catalog(path: Path, apply: bool) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if not fieldnames or "video_filename" not in fieldnames:
        raise ValueError(f"unexpected video catalog schema: {path}")
    kept = [row for row in rows if row.get("video_filename") != THROUGH_SAMPLE_NAME]
    removed = len(rows) - len(kept)
    if apply and removed:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            writer.writerows(kept)
        temporary.replace(path)
    return removed


def _remove_file(path: Path, apply: bool) -> tuple[int, int]:
    if not path.is_file():
        return 0, 0
    size = path.stat().st_size
    if apply:
        path.unlink()
    return 1, size


def _remove_tree(path: Path, apply: bool) -> tuple[int, int]:
    if not path.is_dir():
        return 0, 0
    files = [item for item in path.rglob("*") if item.is_file()]
    count = len(files)
    size = sum(item.stat().st_size for item in files)
    if apply:
        shutil.rmtree(path)
    return count, size


def purge(*, apply: bool, catalog_path: Path) -> dict[str, object]:
    root = REPOSITORY_ROOT.resolve()
    if root.name != "mleague_haihu_creator":
        raise RuntimeError(f"unexpected repository root: {root}")

    counts: Counter[str] = Counter()
    bytes_removed: Counter[str] = Counter()

    tile_root = root / "training_data/tile_candidates/train"
    manifest = tile_root / "manifest.jsonl"
    candidate_ids, group_ids, target_manifest_records = _load_tile_candidate_targets(manifest)
    counts["tileCandidateManifestRecords"] = target_manifest_records

    source_trees = [(root / relative).resolve() for relative in SOURCE_DIRECTORIES]
    for tree in source_trees:
        if root not in tree.parents:
            raise RuntimeError(f"source directory escaped repository root: {tree}")
        removed_count, removed_bytes = _remove_tree(tree, apply)
        counts["sourceDirectoryFiles"] += removed_count
        bytes_removed["sourceDirectoryFiles"] += removed_bytes

    protected_trees = tuple(source_trees)
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(tree == path or tree in path.parents for tree in protected_trees):
            continue
        if _is_prefixed_sample(path):
            removed_count, removed_bytes = _remove_file(path, apply)
            counts["prefixedSampleFiles"] += removed_count
            bytes_removed["prefixedSampleFiles"] += removed_bytes

    if tile_root.is_dir():
        for path in tile_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            stem = path.stem
            if stem in candidate_ids or stem in group_ids:
                removed_count, removed_bytes = _remove_file(path, apply)
                counts["tileCandidateFiles"] += removed_count
                bytes_removed["tileCandidateFiles"] += removed_bytes

    jsonl_paths = [manifest]
    triage = tile_root / "predicted_triage"
    if triage.is_dir():
        jsonl_paths.extend(sorted(triage.glob("*.jsonl")))
    for path in jsonl_paths:
        counts["jsonlRecords"] += _filter_jsonl(path, candidate_ids, apply)

    stale_summary = tile_root / "summary.json"
    if stale_summary.is_file():
        removed_count, removed_bytes = _remove_file(stale_summary, apply)
        counts["staleAggregateFiles"] += removed_count
        bytes_removed["staleAggregateFiles"] += removed_bytes

    for video_name in ROOT_VIDEO_NAMES:
        removed_count, removed_bytes = _remove_file(root / video_name, apply)
        counts["rootVideoFiles"] += removed_count
        bytes_removed["rootVideoFiles"] += removed_bytes
    removed_count, removed_bytes = _remove_file(OBS_ROOT / THROUGH_SAMPLE_NAME, apply)
    counts["obsDuplicateVideoFiles"] += removed_count
    bytes_removed["obsDuplicateVideoFiles"] += removed_bytes

    counts["catalogRows"] = _filter_catalog(catalog_path, apply)

    report: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "non_obs_source_asset_purge",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": False,
        "mode": "apply" if apply else "dry_run",
        "repositoryRoot": root.as_posix(),
        "obsRoot": OBS_ROOT.as_posix(),
        "rootVideoNames": list(ROOT_VIDEO_NAMES),
        "sourcePrefixes": list(SOURCE_PREFIXES),
        "counts": dict(counts),
        "bytes": dict(bytes_removed),
        "totalPhysicalFiles": sum(
            counts[key]
            for key in (
                "sourceDirectoryFiles",
                "prefixedSampleFiles",
                "tileCandidateFiles",
                "staleAggregateFiles",
                "rootVideoFiles",
                "obsDuplicateVideoFiles",
            )
        ),
        "totalPhysicalBytes": sum(bytes_removed.values()),
        "limitations": [
            "Historical documentation and diagnostic JSON reports are retained.",
            "Models trained before this purge are retained but must be retrained before further use.",
            "The tile-candidate summary is removed because its extraction counters cannot be reconstructed from the surviving manifest alone.",
        ],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=OBS_ROOT / "video_catalog.csv",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/non_obs_source_asset_purge.json",
    )
    args = parser.parse_args()
    report = purge(apply=args.apply, catalog_path=args.catalog.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
