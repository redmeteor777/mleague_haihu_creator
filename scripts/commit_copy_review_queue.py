from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def commit_queue(
    root: Path,
    queue: Path,
    *,
    skip_missing: bool = False,
) -> dict[str, int]:
    manifest = queue / "predictions.jsonl"
    records = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pairs: list[tuple[Path, Path]] = []
    already_absent = 0
    for record in records:
        source = root / record["originalPath"]
        target = queue / record["reviewPath"]
        if not source.is_file():
            if skip_missing:
                already_absent += 1
                continue
            raise FileNotFoundError(f"source does not exist: {source}")
        if not target.is_file():
            raise FileNotFoundError(f"copy does not exist: {target}")
        if source.stat().st_size != target.stat().st_size:
            raise ValueError(f"copy size differs: {source} != {target}")
        if _sha256(source) != _sha256(target):
            raise ValueError(f"copy hash differs: {source} != {target}")
        pairs.append((source, target))

    # Path.replace is atomic on this same-volume queue. All pairs are validated
    # before any source is removed.
    for source, target in pairs:
        source.replace(target)

    summary_path = queue / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    policy = summary["predictionPolicy"]
    policy["originalsModified"] = True
    policy["movedFromUnclassified"] = True
    policy["copiedFromUnclassified"] = False
    summary["counts"]["unclassifiedRemaining"] = sum(
        1 for path in (root / "unclassified").iterdir() if path.is_file()
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    readme = queue / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        readme.write_text(
            text.replace("コピーしている", "移動している"),
            encoding="utf-8",
        )
    return {
        "moved": len(pairs),
        "alreadyAbsent": already_absent,
        "unclassifiedRemaining": summary["counts"]["unclassifiedRemaining"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            commit_queue(
                args.root,
                args.queue,
                skip_missing=args.skip_missing,
            ),
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
