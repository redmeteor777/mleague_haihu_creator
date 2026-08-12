from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.frozen_evaluation import (
    append_video_use,
    assert_diagnostic_capacity,
    assert_video_absent_from_snapshot,
    assert_expected_video_identity,
    assert_video_stable,
    assert_video_unused,
    build_training_snapshot,
    compare_model_artifacts,
    estimate_diagnostic_bytes,
    freeze_artifact_tree,
    load_training_snapshot,
    migrate_hog_colour_model_provenance,
    select_regression_rows,
    train_provenance_model,
    verify_training_snapshot,
    verify_frozen_artifact_tree,
    write_run_manifest,
)


def _write_json(path: str | Path, value: object) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def _command_snapshot(args: argparse.Namespace) -> int:
    result = build_training_snapshot(
        args.training_root, args.source_manifest, args.output
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _command_prepare_model(args: argparse.Namespace) -> int:
    before = verify_training_snapshot(args.training_root, args.snapshot)
    result = train_provenance_model(
        args.training_root,
        args.snapshot,
        args.source_manifest,
        args.output_model,
    )
    after = verify_training_snapshot(args.training_root, args.snapshot)
    if before != after:
        raise RuntimeError("training fingerprint changed")
    rows = load_training_snapshot(args.snapshot)
    regression_rows = select_regression_rows(
        rows, per_class=args.regression_per_class
    )
    comparison = compare_model_artifacts(
        args.previous_model,
        args.output_model,
        args.training_root,
        regression_rows,
        probability_tolerance=args.probability_tolerance,
    )
    report = {
        "training": result,
        "regression": comparison,
        "regressionSource": "development-known training snapshot",
    }
    _write_json(args.regression_report, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if comparison["passed"] else 2


def _command_migrate_model(args: argparse.Namespace) -> int:
    result = migrate_hog_colour_model_provenance(
        args.base_model,
        args.training_root,
        args.snapshot,
        args.source_manifest,
        args.output_model,
    )
    provenance = result["provenance"]
    report = {
        "migrationMode": "metadata_only_from_regression_checked_twin",
        "missingProvenanceFields": result["missingProvenanceFields"],
        "modelObjectReusedWithoutMutation": result[
            "modelObjectReusedWithoutMutation"
        ],
        "sampleCount": result["sampleCount"],
        "classCount": result["classCount"],
        "trainingFingerprint": provenance["trainingFingerprint"],
        "snapshotSha256": provenance["snapshotSha256"],
        "sourceManifestSha256": provenance["sourceManifestSha256"],
        "trainingSamplesCount": len(provenance["trainingSamples"]),
    }
    _write_json(args.migration_report, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _command_compare_models(args: argparse.Namespace) -> int:
    rows = load_training_snapshot(args.snapshot)
    comparison = compare_model_artifacts(
        args.previous_model,
        args.output_model,
        args.training_root,
        select_regression_rows(rows, per_class=args.regression_per_class),
        probability_tolerance=args.probability_tolerance,
    )
    report = {
        "regression": comparison,
        "regressionSource": "development-known training snapshot",
    }
    _write_json(args.regression_report, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if comparison["passed"] else 2


def _command_video_preflight(args: argparse.Namespace) -> int:
    stat = assert_video_stable(
        args.video,
        checks=args.stability_checks,
        interval_seconds=args.stability_interval_seconds,
    )
    assert_expected_video_identity(
        args.video,
        stat,
        expected_path=args.expected_path,
        expected_size=args.expected_size,
        expected_mtime=args.expected_mtime,
    )
    assert_video_unused(
        args.video,
        args.registry,
        artifact_roots=args.artifact_root,
    )
    rows = load_training_snapshot(args.snapshot)
    assert_video_absent_from_snapshot(args.video, rows)
    result = {
        "video": str(Path(args.video).resolve()),
        "videoContentRead": False,
        "size": stat.size,
        "mtimeNs": stat.mtime_ns,
        "stabilityChecks": args.stability_checks,
        "stabilityIntervalSeconds": args.stability_interval_seconds,
        "expectedPath": str(Path(args.expected_path).resolve()),
        "expectedSize": args.expected_size,
        "expectedMtime": args.expected_mtime,
        "unusedRegistry": str(Path(args.registry).resolve()),
        "artifactRootsChecked": [
            str(Path(path).resolve()) for path in args.artifact_root
        ],
        "trainingSnapshotOccurrences": 0,
    }
    _write_json(args.report, result)
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _command_capacity(args: argparse.Namespace) -> int:
    required = estimate_diagnostic_bytes(
        args.prediction_calls,
        max_width=args.max_width,
        max_height=args.max_height,
        safety_factor=args.safety_factor,
    )
    result = assert_diagnostic_capacity(
        args.output_root,
        required,
        reserve_bytes=args.reserve_bytes,
    )
    result["predictionCalls"] = args.prediction_calls
    result["maxWidth"] = args.max_width
    result["maxHeight"] = args.max_height
    _write_json(args.report, result)
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _command_register_use(args: argparse.Namespace) -> int:
    row = append_video_use(
        args.registry,
        args.video,
        usage=args.usage,
        run_id=args.run_id,
    )
    print(json.dumps(row, ensure_ascii=False))
    return 0


def _command_run_manifest(args: argparse.Namespace) -> int:
    result = write_run_manifest(
        args.output,
        run_id=args.run_id,
        video_preflight_path=args.video_preflight,
        training_snapshot_path=args.training_snapshot,
        model_path=args.model,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _command_freeze(args: argparse.Namespace) -> int:
    result = freeze_artifact_tree(args.artifact_root, args.output)
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _command_verify_freeze(args: argparse.Namespace) -> int:
    result = verify_frozen_artifact_tree(args.manifest)
    print(json.dumps(result, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    snapshot = commands.add_parser("snapshot-training")
    snapshot.add_argument("--training-root", required=True)
    snapshot.add_argument("--source-manifest", required=True)
    snapshot.add_argument("--output", required=True)
    snapshot.set_defaults(func=_command_snapshot)

    model = commands.add_parser("prepare-model")
    model.add_argument("--training-root", required=True)
    model.add_argument("--source-manifest", required=True)
    model.add_argument("--snapshot", required=True)
    model.add_argument("--previous-model", required=True)
    model.add_argument("--output-model", required=True)
    model.add_argument("--regression-report", required=True)
    model.add_argument("--regression-per-class", type=int, default=8)
    model.add_argument("--probability-tolerance", type=float, default=1e-6)
    model.set_defaults(func=_command_prepare_model)

    migrate_model = commands.add_parser("migrate-model-provenance")
    migrate_model.add_argument("--training-root", required=True)
    migrate_model.add_argument("--source-manifest", required=True)
    migrate_model.add_argument("--snapshot", required=True)
    migrate_model.add_argument("--base-model", required=True)
    migrate_model.add_argument("--output-model", required=True)
    migrate_model.add_argument("--migration-report", required=True)
    migrate_model.set_defaults(func=_command_migrate_model)

    compare_models = commands.add_parser("compare-models")
    compare_models.add_argument("--training-root", required=True)
    compare_models.add_argument("--snapshot", required=True)
    compare_models.add_argument("--previous-model", required=True)
    compare_models.add_argument("--output-model", required=True)
    compare_models.add_argument("--regression-report", required=True)
    compare_models.add_argument("--regression-per-class", type=int, default=8)
    compare_models.add_argument("--probability-tolerance", type=float, default=1e-6)
    compare_models.set_defaults(func=_command_compare_models)

    video = commands.add_parser("video-preflight")
    video.add_argument("--video", required=True)
    video.add_argument("--expected-path", required=True)
    video.add_argument("--expected-size", type=int, required=True)
    video.add_argument(
        "--expected-mtime",
        required=True,
        help="ISO-8601 timestamp including UTC offset",
    )
    video.add_argument("--snapshot", required=True)
    video.add_argument("--registry", required=True)
    video.add_argument(
        "--artifact-root",
        action="append",
        default=[str(REPOSITORY_ROOT / "tmp" / "pipeline_evaluation")],
    )
    video.add_argument("--report", required=True)
    video.add_argument("--stability-checks", type=int, default=3)
    video.add_argument("--stability-interval-seconds", type=float, default=5.0)
    video.set_defaults(func=_command_video_preflight)

    capacity = commands.add_parser("diagnostic-capacity")
    capacity.add_argument("--prediction-calls", type=int, required=True)
    capacity.add_argument("--max-width", type=int, required=True)
    capacity.add_argument("--max-height", type=int, required=True)
    capacity.add_argument("--output-root", required=True)
    capacity.add_argument("--reserve-bytes", type=int, default=2 * 1024**3)
    capacity.add_argument("--safety-factor", type=float, default=1.5)
    capacity.add_argument("--report", required=True)
    capacity.set_defaults(func=_command_capacity)

    register = commands.add_parser("register-video-use")
    register.add_argument("--video", required=True)
    register.add_argument("--registry", required=True)
    register.add_argument("--run-id", required=True)
    register.add_argument(
        "--usage",
        required=True,
        choices=[
            "automatic_scan",
            "evaluation",
            "model_training",
            "diagnostic_content_read",
        ],
    )
    register.set_defaults(func=_command_register_use)

    run_manifest = commands.add_parser("write-run-manifest")
    run_manifest.add_argument("--run-id", required=True)
    run_manifest.add_argument("--video-preflight", required=True)
    run_manifest.add_argument("--training-snapshot", required=True)
    run_manifest.add_argument("--model", required=True)
    run_manifest.add_argument("--output", required=True)
    run_manifest.set_defaults(func=_command_run_manifest)

    freeze = commands.add_parser("freeze-automatic")
    freeze.add_argument("--artifact-root", required=True)
    freeze.add_argument("--output", required=True)
    freeze.set_defaults(func=_command_freeze)

    verify_freeze = commands.add_parser("verify-freeze")
    verify_freeze.add_argument("--manifest", required=True)
    verify_freeze.set_defaults(func=_command_verify_freeze)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
