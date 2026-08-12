from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.frozen_evaluation import run_foreground_stage


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--log-root", required=True)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="record that this stage does not read video content",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    result = run_foreground_stage(
        command,
        args.log_root,
        stage=args.stage,
        timeout_seconds=args.timeout_seconds,
        video_content_read=False if args.metadata_only else None,
    )
    print(json.dumps(result, ensure_ascii=False))
    return int(result["returnCode"])


if __name__ == "__main__":
    raise SystemExit(main())
