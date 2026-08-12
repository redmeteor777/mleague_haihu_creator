from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mleague_haihu_creator.reference_round_evaluation import evaluate_east1_artifacts


def _read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--river", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate_east1_artifacts(
        reference=_read(args.raw),
        observations=_read(args.observations),
        grouped_events=_read(args.events),
        nameplate_classes=_read(args.classes),
        visible_paths=_read(args.paths),
        river=_read(args.river),
        class_to_player={
            "plate-class-1": 2,
            "plate-class-2": 0,
            "plate-class-3": 1,
            "plate-class-4": 3,
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
