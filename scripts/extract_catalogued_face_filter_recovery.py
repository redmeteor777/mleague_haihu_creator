from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from mleague_haihu_creator.training_candidate_extraction import (
    extract_diverse_tile_training_candidates,
)


def _catalogued_training_videos(
    video_dir: Path,
    catalog: Path,
) -> list[Path]:
    with catalog.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = [
        row["video_filename"]
        for row in rows
        if row["training_data_generated"].strip().lower() == "true"
    ]
    if not names:
        raise ValueError("catalog has no training_data_generated=true rows")
    if len(set(names)) != len(names):
        raise ValueError("catalog contains duplicate generated video filenames")
    videos = [video_dir / name for name in names]
    missing = [str(path) for path in videos if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} catalogued videos do not exist: {missing}"
        )
    return videos


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    videos = _catalogued_training_videos(args.video_dir, args.catalog)

    def progress(frame_count: int, candidate_count: int) -> None:
        print(
            f"sampled={frame_count} recovery_candidates={candidate_count}",
            flush=True,
        )

    summary = extract_diverse_tile_training_candidates(
        videos,
        args.output_dir,
        interval_seconds=5.0,
        output_width=960,
        duplicate_window_seconds=60.0,
        maximum_hash_distance=4,
        maximum_candidates_per_timestamp=8,
        candidate_selection_mode="face_filter_recovery",
        progress=progress,
    )
    allowlist = {
        "schemaVersion": 1,
        "catalog": str(args.catalog),
        "catalogSha256": sha256(args.catalog.read_bytes()).hexdigest(),
        "selection": "training_data_generated=true",
        "videoCount": len(videos),
        "videos": [path.name for path in videos],
    }
    (args.output_dir / "input_allowlist.json").write_text(
        json.dumps(allowlist, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "videoCount": len(videos),
                "acceptedCandidates": summary["counts"]["acceptedCandidates"],
                "outputDirectory": str(args.output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
