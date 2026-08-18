from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT_RELATIVE = Path("tmp/hand_label_material/sort_by_count")
SOURCE_LABELS = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
    "not_a_hand",
    "exclude",
    "b_side",
    "skip_ambiguous",
)
NEAR_DUPLICATE_PATTERN = re.compile(r"^(?P<prefix>.+)-(?P<index>\d+)\.jpg$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d%H%M%S")


def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _source_files(source_root: Path) -> tuple[tuple[Path, str], ...]:
    files: list[tuple[Path, str]] = []
    for label in SOURCE_LABELS:
        label_root = source_root / label
        if not label_root.is_dir():
            raise FileNotFoundError(f"required source label directory is missing: {label_root}")
        files.extend(
            (path, label)
            for path in label_root.rglob("*")
            if path.is_file()
        )
    return tuple(
        sorted(
            files,
            key=lambda item: item[0].relative_to(source_root).as_posix(),
        )
    )


def _read_dimensions(path: Path) -> tuple[int | None, int | None, str | None]:
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
        return int(width), int(height), None
    except Exception as error:  # Pillow raises several format-specific exceptions.
        return None, None, str(error)


def _assign_duplicate_groups(records: list[dict[str, object]]) -> None:
    by_sha: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        by_sha[str(record["sha256"])].append(record)
    groups = [
        sorted(group, key=lambda record: str(record["relativePath"]))
        for group in by_sha.values()
        if len(group) >= 2
    ]
    groups.sort(key=lambda group: str(group[0]["relativePath"]))
    for group_id, group in enumerate(groups, start=1):
        for record in group:
            record["duplicateGroupId"] = group_id


def _assign_near_duplicate_groups(records: list[dict[str, object]]) -> None:
    by_prefix: dict[str, list[tuple[int, dict[str, object]]]] = defaultdict(list)
    for record in records:
        filename = Path(str(record["relativePath"])).name
        match = NEAR_DUPLICATE_PATTERN.fullmatch(filename)
        if match is not None:
            by_prefix[match.group("prefix")].append(
                (int(match.group("index")), record)
            )

    next_group_id = 1
    for prefix in sorted(by_prefix):
        entries = sorted(
            by_prefix[prefix],
            key=lambda item: (item[0], str(item[1]["relativePath"])),
        )
        chains: list[list[tuple[int, dict[str, object]]]] = []
        chain: list[tuple[int, dict[str, object]]] = []
        for entry in entries:
            if chain and entry[0] - chain[-1][0] > 3:
                chains.append(chain)
                chain = []
            chain.append(entry)
        if chain:
            chains.append(chain)
        for candidate_chain in chains:
            if len(candidate_chain) < 2:
                continue
            for _, record in candidate_chain:
                record["nearDuplicateGroupId"] = next_group_id
            next_group_id += 1


def _summary_markdown(records: list[dict[str, object]]) -> str:
    label_counts = Counter(str(record["currentLabel"]) for record in records)
    duplicate_ids = {
        int(record["duplicateGroupId"])
        for record in records
        if record["duplicateGroupId"] is not None
    }
    near_duplicate_ids = {
        int(record["nearDuplicateGroupId"])
        for record in records
        if record["nearDuplicateGroupId"] is not None
    }
    duplicate_file_count = sum(record["duplicateGroupId"] is not None for record in records)
    near_duplicate_file_count = sum(
        record["nearDuplicateGroupId"] is not None for record in records
    )
    contamination_counts = Counter(
        str(record["contaminationReason"])
        for record in records
        if record["contaminationFlag"]
    )

    lines = [
        "# 手牌長教師データ棚卸サマリー",
        "",
        "## currentLabel別件数",
        "",
        "| currentLabel | 件数 |",
        "|---|---:|",
    ]
    lines.extend(f"| `{label}` | {label_counts[label]} |" for label in SOURCE_LABELS)
    lines.extend(
        [
            f"| **合計** | **{len(records)}** |",
            "",
            "## 重複候補",
            "",
            "| 種別 | グループ数 | 対象ファイル数 |",
            "|---|---:|---:|",
            f"| 完全重複 | {len(duplicate_ids)} | {duplicate_file_count} |",
            f"| 近接重複候補 | {len(near_duplicate_ids)} | {near_duplicate_file_count} |",
            "",
            "## 混入疑い",
            "",
            "| 理由 | 件数 |",
            "|---|---:|",
            f"| `read_error` | {contamination_counts['read_error']} |",
            f"| `unexpected_dimensions` | {contamination_counts['unexpected_dimensions']} |",
            f"| **合計** | **{sum(contamination_counts.values())}** |",
            "",
        ]
    )
    return "\n".join(lines)


def inventory_assets(
    *,
    source_root: Path,
    output_root: Path,
    source_root_display: str = SOURCE_ROOT_RELATIVE.as_posix(),
) -> dict[str, object]:
    if output_root.exists():
        raise FileExistsError(f"output directory already exists: {output_root}")
    files = _source_files(source_root)
    records: list[dict[str, object]] = []
    for path, label in files:
        relative_path = path.relative_to(source_root).as_posix()
        width, height, read_error = _read_dimensions(path)
        if read_error is not None:
            contamination_reason = "read_error"
        elif (width, height) != (480, 270):
            contamination_reason = "unexpected_dimensions"
        else:
            contamination_reason = None
        records.append(
            {
                "relativePath": relative_path,
                "sha256": _sha256(path),
                "currentLabel": label,
                "width": width,
                "height": height,
                "readError": read_error,
                "duplicateGroupId": None,
                "nearDuplicateGroupId": None,
                "contaminationFlag": contamination_reason is not None,
                "contaminationReason": contamination_reason,
            }
        )
    _assign_duplicate_groups(records)
    _assign_near_duplicate_groups(records)
    artifact: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hand_band_training_asset_inventory",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "generatedAt": _iso_now(),
        "sourceRoot": source_root_display,
        "totalFiles": len(records),
        "records": records,
    }
    output_root.mkdir(parents=True)
    (output_root / "manifest.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_root / "summary.md").write_text(
        _summary_markdown(records), encoding="utf-8"
    )
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=REPOSITORY_ROOT / SOURCE_ROOT_RELATIVE,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else REPOSITORY_ROOT / f"tmp/hand_band_inventory_{_timestamp()}"
    )
    artifact = inventory_assets(source_root=source_root, output_root=output_root)
    print(
        json.dumps(
            {
                "manifest": (output_root / "manifest.json").resolve().as_posix(),
                "totalFiles": artifact["totalFiles"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
