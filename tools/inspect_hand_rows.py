from __future__ import annotations

import argparse
from pathlib import Path

from mleague_haihu_creator.hand_vision import make_candidate_contact_sheet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-score", type=float, default=120.0)
    args = parser.parse_args()
    count = make_candidate_contact_sheet(
        sorted(args.frames.glob("*.jpg")),
        args.output,
        minimum_score=args.minimum_score,
    )
    print(f"wrote {count} candidates: {args.output}")


if __name__ == "__main__":
    main()
