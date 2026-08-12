from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mleague_haihu_creator.cli import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "recognize",
                "--shots", "tmp/full_sample/east1_states/hand_shots.json",
                "--round-id", "1z1-0",
                "--root", ".",
                "--calibration-dir", "tmp/full_sample/calibration_verified",
                "--classifier", "exemplar-pixel",
                *[value for count in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14) for value in ("--count", str(count))],
                "--color-map", "green=0,2",
                "--color-map", "blue=3",
                "--tile-candidate-limit", "5",
                "--hand-candidate-limit", "64",
                "--output", "tmp/full_sample/east1_states/observations_east1_quota_v2.json",
                "--review-output", "tmp/full_sample/east1_states/reviews_east1_quota_v2.json",
            ]
        )
    )
