from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import joblib
import numpy as np
from PIL import Image

from .learned_tile_classifier import (
    HOG_COLOUR_FEATURE_ID,
    HOG_COLOUR_MODEL_CONFIG,
    TILE_FOLDER_CODES,
    hog_colour_feature,
    train_hog_colour_svm_from_snapshot,
    validate_hog_colour_model_payload,
)


TEXT_ARTIFACT_SUFFIXES = {
    ".csv", ".json", ".jsonl", ".yaml", ".yml"
}
DISQUALIFYING_VIDEO_USES = {
    "automatic_scan",
    "evaluation",
    "model_training",
    "diagnostic_content_read",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _load_source_video_by_filename(
    manifest_path: str | Path,
) -> dict[str, str]:
    result: dict[str, str] = {}
    with Path(manifest_path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            filename = Path(
                str(
                    row.get("path")
                    or row.get("outputPath")
                    or row.get("imagePath")
                    or ""
                )
            ).name
            if not filename:
                continue
            source = str(row.get("sourceVideo") or row.get("source_video") or "")
            previous = result.get(filename)
            if previous is not None and previous != source:
                raise ValueError(
                    f"manifest filename has conflicting sourceVideo at "
                    f"line {line_number}: {filename}"
                )
            result[filename] = source
    return result


def build_training_snapshot(
    training_root: str | Path,
    source_manifest_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    root = Path(training_root).resolve()
    source_by_filename = _load_source_video_by_filename(source_manifest_path)
    rows: list[dict[str, Any]] = []
    sha_labels: dict[str, set[str]] = {}
    missing_source: list[str] = []
    for label in TILE_FOLDER_CODES:
        directory = root / "classified" / "full" / label
        for path in sorted(directory.glob("*.png")):
            if not path.is_file():
                continue
            digest = sha256_file(path)
            source_video = source_by_filename.get(path.name, "")
            if not source_video:
                missing_source.append(path.name)
            row = {
                "relativePath": path.relative_to(root).as_posix(),
                "label": label,
                "sha256": digest,
                "sourceVideo": source_video,
            }
            rows.append(row)
            sha_labels.setdefault(digest, set()).add(label)
    if not rows:
        raise ValueError("training snapshot is empty")
    present = {row["label"] for row in rows}
    missing_classes = sorted(set(TILE_FOLDER_CODES) - present)
    if missing_classes:
        raise ValueError(f"training classes are missing: {missing_classes}")
    conflicting = {
        digest: sorted(labels)
        for digest, labels in sha_labels.items()
        if len(labels) > 1
    }
    if conflicting:
        raise ValueError(
            f"identical image SHA exists under multiple labels: {conflicting}"
        )
    if missing_source:
        preview = ", ".join(missing_source[:10])
        raise ValueError(
            f"sourceVideo is missing for {len(missing_source)} images: {preview}"
        )
    rows.sort(key=lambda row: (row["label"], row["relativePath"]))
    body = "".join(_canonical_json(row) + "\n" for row in rows)
    fingerprint = hashlib.sha256(body.encode("utf-8")).hexdigest().upper()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(output)
    return {
        "sampleCount": len(rows),
        "classCount": len(present),
        "trainingFingerprint": fingerprint,
        "snapshotSha256": sha256_file(output),
        "sourceManifestSha256": sha256_file(source_manifest_path),
    }


def load_training_snapshot(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_training_snapshot(
    training_root: str | Path,
    snapshot_path: str | Path,
) -> str:
    root = Path(training_root).resolve()
    rows = load_training_snapshot(snapshot_path)
    canonical = "".join(_canonical_json(row) + "\n" for row in rows)
    for row in rows:
        relative = Path(str(row["relativePath"]))
        path = (root / relative).resolve()
        if root not in path.parents:
            raise ValueError(f"snapshot path escapes training root: {relative}")
        actual = sha256_file(path)
        if actual != str(row["sha256"]).upper():
            raise ValueError(f"training image changed after snapshot: {relative}")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest().upper()


def assert_video_absent_from_snapshot(
    video_path: str | Path,
    snapshot_rows: Iterable[Mapping[str, Any]],
) -> None:
    target = os.path.normcase(str(Path(video_path).resolve()))
    matches = [
        str(row["relativePath"])
        for row in snapshot_rows
        if row.get("sourceVideo")
        and os.path.normcase(str(Path(str(row["sourceVideo"])).resolve())) == target
    ]
    if matches:
        raise ValueError(
            f"evaluation video occurs in training snapshot: {len(matches)} images"
        )


def train_provenance_model(
    training_root: str | Path,
    snapshot_path: str | Path,
    source_manifest_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    before = verify_training_snapshot(training_root, snapshot_path)
    rows = load_training_snapshot(snapshot_path)
    provenance = _model_provenance(
        rows,
        training_fingerprint=before,
        snapshot_sha256=sha256_file(snapshot_path),
        source_manifest_sha256=sha256_file(source_manifest_path),
    )
    metadata = train_hog_colour_svm_from_snapshot(
        training_root,
        rows,
        output_path,
        provenance=provenance,
    )
    after = verify_training_snapshot(training_root, snapshot_path)
    if before != after:
        Path(output_path).unlink(missing_ok=True)
        raise RuntimeError("training snapshot changed during model training")
    return metadata


def _model_provenance(
    rows: Iterable[Mapping[str, Any]],
    *,
    training_fingerprint: str,
    snapshot_sha256: str,
    source_manifest_sha256: str,
) -> dict[str, Any]:
    return {
        "trainingFingerprint": training_fingerprint,
        "snapshotSha256": snapshot_sha256,
        "sourceManifestSha256": source_manifest_sha256,
        "trainingSamples": [dict(row) for row in rows],
        "featureId": HOG_COLOUR_FEATURE_ID,
        "modelConfig": HOG_COLOUR_MODEL_CONFIG,
    }


def migrate_hog_colour_model_provenance(
    base_model_path: str | Path,
    training_root: str | Path,
    snapshot_path: str | Path,
    source_manifest_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Attach complete provenance to an already regression-checked twin.

    This migration is valid only when the frozen snapshot still hashes to the
    current training files.  It does not refit or alter the sklearn pipeline.
    """
    before = verify_training_snapshot(training_root, snapshot_path)
    rows = load_training_snapshot(snapshot_path)
    payload = joblib.load(base_model_path)
    validation_error: str | None = None
    try:
        validate_hog_colour_model_payload(payload, require_provenance=True)
    except ValueError as exc:
        validation_error = str(exc)
    if validation_error is None:
        missing_fields: list[str] = []
    else:
        prefix = "frozen model provenance is incomplete: "
        if not validation_error.startswith(prefix):
            raise ValueError(
                "base model failed provenance validation for a reason other "
                f"than missing fields: {validation_error}"
            )
        import ast

        parsed = ast.literal_eval(validation_error[len(prefix) :])
        if not isinstance(parsed, list) or not all(
            isinstance(value, str) for value in parsed
        ):
            raise ValueError("could not parse missing provenance fields")
        missing_fields = parsed
    if int(payload.get("sampleCount", -1)) != len(rows):
        raise ValueError("base model sample count differs from training snapshot")
    if int(payload.get("classCount", -1)) != len({row["label"] for row in rows}):
        raise ValueError("base model class count differs from training snapshot")

    expected = _model_provenance(
        rows,
        training_fingerprint=before,
        snapshot_sha256=sha256_file(snapshot_path),
        source_manifest_sha256=sha256_file(source_manifest_path),
    )
    unsupported = sorted(set(missing_fields) - set(expected))
    if unsupported:
        raise ValueError(f"missing provenance fields cannot be derived: {unsupported}")
    existing = payload.get("provenance")
    provenance = dict(existing) if isinstance(existing, Mapping) else {}
    for key, expected_value in expected.items():
        if key in provenance and provenance[key] != expected_value:
            raise ValueError(f"existing provenance differs from source: {key}")
    for key in missing_fields:
        provenance[key] = expected[key]

    migrated = dict(payload)
    migrated["provenance"] = provenance
    if migrated["model"] is not payload["model"]:
        raise RuntimeError("model object was replaced during provenance migration")
    validate_hog_colour_model_payload(migrated, require_provenance=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    joblib.dump(migrated, temporary)
    temporary.replace(output)
    after = verify_training_snapshot(training_root, snapshot_path)
    if before != after:
        output.unlink(missing_ok=True)
        raise RuntimeError("training snapshot changed during provenance migration")
    metadata = {key: value for key, value in migrated.items() if key != "model"}
    metadata["missingProvenanceFields"] = missing_fields
    metadata["modelObjectReusedWithoutMutation"] = True
    return metadata


def select_regression_rows(
    snapshot_rows: Iterable[Mapping[str, Any]],
    *,
    per_class: int = 8,
) -> list[dict[str, Any]]:
    if per_class < 1:
        raise ValueError("per_class must be positive")
    grouped: dict[str, list[dict[str, Any]]] = {
        label: [] for label in TILE_FOLDER_CODES
    }
    for row in snapshot_rows:
        grouped[str(row["label"])].append(dict(row))
    result: list[dict[str, Any]] = []
    for label in TILE_FOLDER_CODES:
        ordered = sorted(
            grouped[label],
            key=lambda row: (str(row["sha256"]), str(row["relativePath"])),
        )
        if not ordered:
            raise ValueError(f"regression class is missing: {label}")
        result.extend(ordered[:per_class])
    return result


def compare_model_artifacts(
    previous_model_path: str | Path,
    candidate_model_path: str | Path,
    training_root: str | Path,
    regression_rows: Iterable[Mapping[str, Any]],
    *,
    probability_tolerance: float = 1e-6,
) -> dict[str, Any]:
    previous = joblib.load(previous_model_path)
    candidate = joblib.load(candidate_model_path)
    # The previous artifact may predate mandatory provenance.  This function
    # is a diagnostic migration gate, not a production load path.
    validate_hog_colour_model_payload(previous, require_provenance=False)
    validate_hog_colour_model_payload(candidate, require_provenance=True)
    old_model = previous["model"]
    new_model = candidate["model"]
    old_classes = [str(value) for value in old_model[-1].classes_]
    new_classes = [str(value) for value in new_model[-1].classes_]
    if old_classes != new_classes:
        raise ValueError("old and new model class orders differ")
    root = Path(training_root).resolve()
    total = top1_equal = top3_equal = 0
    max_probability_delta = 0.0
    for row in regression_rows:
        path = (root / str(row["relativePath"])).resolve()
        if sha256_file(path) != str(row["sha256"]).upper():
            raise ValueError(f"regression image hash mismatch: {path}")
        with Image.open(path) as image:
            feature = hog_colour_feature(np.asarray(image.convert("RGB")))
        old_scores = old_model.predict_proba(np.asarray([feature]))[0]
        new_scores = new_model.predict_proba(np.asarray([feature]))[0]
        old_order = np.argsort(old_scores)[::-1]
        new_order = np.argsort(new_scores)[::-1]
        top1_equal += int(old_order[0] == new_order[0])
        top3_equal += int(
            old_order[:3].tolist() == new_order[:3].tolist()
        )
        max_probability_delta = max(
            max_probability_delta,
            float(np.max(np.abs(old_scores - new_scores))),
        )
        total += 1
    result = {
        "sampleCount": total,
        "top1Equal": top1_equal,
        "top3Equal": top3_equal,
        "maxProbabilityDelta": max_probability_delta,
        "probabilityTolerance": probability_tolerance,
    }
    result["passed"] = bool(
        total
        and top1_equal == total
        and top3_equal == total
        and max_probability_delta <= probability_tolerance
    )
    return result


@dataclass(frozen=True)
class VideoStat:
    size: int
    mtime_ns: int


def assert_video_stable(
    path: str | Path,
    *,
    checks: int = 3,
    interval_seconds: float = 5.0,
    sleeper: Callable[[float], None] = time.sleep,
) -> VideoStat:
    if checks < 2:
        raise ValueError("checks must be at least 2")
    video = Path(path)
    observed: list[VideoStat] = []
    for index in range(checks):
        stat = video.stat()
        observed.append(VideoStat(stat.st_size, stat.st_mtime_ns))
        if index + 1 < checks:
            sleeper(interval_seconds)
    if len(set(observed)) != 1:
        raise RuntimeError(f"video is still changing: {observed}")
    if observed[0].size <= 0:
        raise RuntimeError("video is empty")
    with video.open("rb"):
        pass
    return observed[0]


def assert_expected_video_identity(
    path: str | Path,
    observed: VideoStat,
    *,
    expected_path: str | Path,
    expected_size: int,
    expected_mtime: str,
) -> None:
    actual_path = Path(path).resolve()
    required_path = Path(expected_path).resolve()
    if os.path.normcase(str(actual_path)) != os.path.normcase(str(required_path)):
        raise RuntimeError(
            f"unexpected video path: actual={actual_path}, expected={required_path}"
        )
    if observed.size != expected_size:
        raise RuntimeError(
            f"unexpected video size: actual={observed.size}, "
            f"expected={expected_size}"
        )
    parsed = datetime.fromisoformat(expected_mtime)
    if parsed.tzinfo is None:
        raise ValueError("expected_mtime must include a UTC offset")
    expected_seconds = int(parsed.timestamp())
    actual_seconds = observed.mtime_ns // 1_000_000_000
    if actual_seconds != expected_seconds:
        raise RuntimeError(
            f"unexpected video mtime: actualSeconds={actual_seconds}, "
            f"expectedSeconds={expected_seconds}"
        )


def read_video_use_registry(path: str | Path) -> list[dict[str, Any]]:
    registry = Path(path)
    if not registry.exists():
        return []
    with registry.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_video_use(
    registry_path: str | Path,
    video_path: str | Path,
    *,
    usage: str,
    run_id: str,
    process_id: int | None = None,
) -> dict[str, Any]:
    if usage not in DISQUALIFYING_VIDEO_USES:
        raise ValueError(f"unsupported video usage: {usage}")
    video = Path(video_path).resolve()
    target = os.path.normcase(str(video))
    prior = [
        row
        for row in read_video_use_registry(registry_path)
        if row.get("usage") in DISQUALIFYING_VIDEO_USES
        and os.path.normcase(str(Path(str(row["videoPath"])).resolve())) == target
    ]
    if prior:
        raise RuntimeError(
            f"video already has a disqualifying use record: {len(prior)}"
        )
    stat = video.stat()
    row = {
        "recordedAt": _utc_now(),
        "usage": usage,
        "runId": run_id,
        "videoPath": str(video),
        "videoSize": stat.st_size,
        "videoMtimeNs": stat.st_mtime_ns,
        "processId": process_id or os.getpid(),
    }
    registry = Path(registry_path)
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(_canonical_json(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return row


def find_video_references(
    video_path: str | Path,
    artifact_roots: Iterable[str | Path],
) -> list[str]:
    video = Path(video_path).resolve()
    needles = {
        os.path.normcase(str(video)),
        os.path.normcase(video.name),
        os.path.normcase(video.stem),
    }
    matches: list[str] = []
    for raw_root in artifact_roots:
        root = Path(raw_root)
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_ARTIFACT_SUFFIXES:
                continue
            try:
                content = path.read_text(encoding="utf-8-sig", errors="ignore")
                if path.suffix.lower() == ".jsonl":
                    relevant_lines = []
                    for line in content.splitlines():
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except (json.JSONDecodeError, ValueError):
                            relevant_lines.append(line)
                            continue
                        if (
                            isinstance(record, dict)
                            and (
                                record.get("videoContentRead") is False
                                or record.get("stage") == "video_preflight"
                            )
                        ):
                            continue
                        relevant_lines.append(line)
                    content = "\n".join(relevant_lines)
                try:
                    parsed = json.loads(content)
                except (json.JSONDecodeError, ValueError):
                    parsed = None
                if (
                    isinstance(parsed, dict)
                    and parsed.get("videoContentRead") is False
                ):
                    continue
                folded = os.path.normcase(content)
                if any(needle in folded for needle in needles):
                    matches.append(str(path.resolve()))
            except OSError:
                continue
    return sorted(set(matches))


def assert_video_unused(
    video_path: str | Path,
    registry_path: str | Path,
    *,
    artifact_roots: Iterable[str | Path] = (),
) -> None:
    target = os.path.normcase(str(Path(video_path).resolve()))
    prior = [
        row
        for row in read_video_use_registry(registry_path)
        if row.get("usage") in DISQUALIFYING_VIDEO_USES
        and os.path.normcase(str(Path(str(row["videoPath"])).resolve())) == target
    ]
    references = find_video_references(video_path, artifact_roots)
    if prior or references:
        raise RuntimeError(
            f"video is not unused: registry={len(prior)}, "
            f"artifactReferences={references}"
        )


def estimate_diagnostic_bytes(
    prediction_calls: int,
    *,
    max_width: int,
    max_height: int,
    safety_factor: float = 1.5,
    fixed_overhead_bytes: int = 64 * 1024 * 1024,
) -> int:
    if min(prediction_calls, max_width, max_height) < 0:
        raise ValueError("capacity inputs must be non-negative")
    raw_rgb_and_png_overhead = max_width * max_height * 3 + 2048
    return int(
        prediction_calls * raw_rgb_and_png_overhead * safety_factor
        + fixed_overhead_bytes
    )


def assert_diagnostic_capacity(
    output_root: str | Path,
    required_bytes: int,
    *,
    reserve_bytes: int = 2 * 1024 * 1024 * 1024,
) -> dict[str, int]:
    free = shutil.disk_usage(Path(output_root).resolve()).free
    if free - reserve_bytes < required_bytes:
        raise RuntimeError(
            f"insufficient diagnostic storage: free={free}, "
            f"reserve={reserve_bytes}, required={required_bytes}"
        )
    return {
        "freeBytes": free,
        "reserveBytes": reserve_bytes,
        "requiredBytes": required_bytes,
    }


def write_run_manifest(
    output_path: str | Path,
    *,
    run_id: str,
    video_preflight_path: str | Path,
    training_snapshot_path: str | Path,
    model_path: str | Path,
) -> dict[str, Any]:
    output = Path(output_path)
    run_root = output.parent.resolve()
    inputs = {
        "videoPreflight": Path(video_preflight_path).resolve(),
        "trainingSnapshot": Path(training_snapshot_path).resolve(),
        "model": Path(model_path).resolve(),
    }
    for name, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"run manifest input is missing: {name}={path}")
        if run_root not in path.parents:
            raise ValueError(f"run manifest input escapes run root: {name}={path}")
    preflight = json.loads(inputs["videoPreflight"].read_text(encoding="utf-8"))
    payload = {
        "schemaVersion": 1,
        "artifactType": "frozen_evaluation_run_manifest",
        "createdAt": _utc_now(),
        "runId": run_id,
        "runRoot": str(run_root),
        "video": preflight["video"],
        "videoSize": preflight["size"],
        "videoMtimeNs": preflight["mtimeNs"],
        "videoContentReadAtCreation": False,
        "inputs": {
            name: {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for name, path in inputs.items()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return payload


def freeze_artifact_tree(
    artifact_root: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    root = Path(artifact_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError("automatic artifact tree is empty")
    payload = {
        "schemaVersion": 1,
        "artifactType": "frozen_automatic_artifact_manifest",
        "createdAt": _utc_now(),
        "artifactRoot": str(root),
        "files": [
            {
                "relativePath": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in files
        ],
    }
    output = Path(manifest_path)
    if root == output.resolve() or root in output.resolve().parents:
        raise ValueError("freeze manifest must be outside the frozen artifact tree")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return payload


def verify_frozen_artifact_tree(manifest_path: str | Path) -> dict[str, Any]:
    manifest = Path(manifest_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    root = Path(payload["artifactRoot"]).resolve()
    expected = {
        str(row["relativePath"]): row for row in payload.get("files", [])
    }
    actual_paths = sorted(path for path in root.rglob("*") if path.is_file())
    actual = {path.relative_to(root).as_posix(): path for path in actual_paths}
    missing = sorted(set(expected) - set(actual))
    added = sorted(set(actual) - set(expected))
    changed = []
    for relative in sorted(set(expected) & set(actual)):
        row = expected[relative]
        path = actual[relative]
        if (
            path.stat().st_size != int(row["size"])
            or sha256_file(path) != str(row["sha256"]).upper()
        ):
            changed.append(relative)
    result = {
        "manifest": str(manifest.resolve()),
        "artifactRoot": str(root),
        "expectedFiles": len(expected),
        "actualFiles": len(actual),
        "missing": missing,
        "added": added,
        "changed": changed,
    }
    result["passed"] = not (missing or added or changed)
    if not result["passed"]:
        raise RuntimeError(f"frozen automatic artifacts changed: {result}")
    return result


def run_foreground_stage(
    command: Sequence[str],
    log_root: str | Path,
    *,
    stage: str,
    timeout_seconds: float | None = None,
    video_content_read: bool | None = None,
) -> dict[str, Any]:
    if not command:
        raise ValueError("command must not be empty")
    logs = Path(log_root)
    logs.mkdir(parents=True, exist_ok=True)
    stdout_path = logs / f"{stage}.stdout.log"
    stderr_path = logs / f"{stage}.stderr.log"
    audit_path = logs / "process_audit.jsonl"
    started_at = _utc_now()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            list(command),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            shell=False,
        )
        start_record = {
            "event": "started",
            "stage": stage,
            "pid": process.pid,
            "startedAt": started_at,
            "command": list(command),
        }
        if video_content_read is not None:
            start_record["videoContentRead"] = video_content_read
        with audit_path.open("a", encoding="utf-8", newline="\n") as audit:
            audit.write(_canonical_json(start_record) + "\n")
            audit.flush()
            os.fsync(audit.fileno())
        timed_out = False
        try:
            return_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.terminate()
            try:
                return_code = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                return_code = process.wait()
    end_record = {
        "event": "finished",
        "stage": stage,
        "pid": process.pid,
        "startedAt": started_at,
        "endedAt": _utc_now(),
        "returnCode": return_code,
        "timedOut": timed_out,
        "stdoutPath": str(stdout_path.resolve()),
        "stderrPath": str(stderr_path.resolve()),
    }
    if video_content_read is not None:
        end_record["videoContentRead"] = video_content_read
    with audit_path.open("a", encoding="utf-8", newline="\n") as audit:
        audit.write(_canonical_json(end_record) + "\n")
        audit.flush()
        os.fsync(audit.fileno())
    return end_record
