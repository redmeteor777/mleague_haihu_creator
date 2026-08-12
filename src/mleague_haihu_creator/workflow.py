from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .artifacts import read_json, write_json_atomic
from .beam_search import BeamSearchConfig
from .export_pipeline import export_reconstructed_game
from .fact_check import (
    build_fact_check,
    finalize_fact_checked_candidate,
    sha256_file,
)
from .reconstruction_pipeline import reconstruct_manifest
from .validation import validate_reconstructed
from .participant_panel import validate_participant_artifact


RECONSTRUCTION_REVIEWS_EXIT_CODE = 5


def _fingerprint(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RunOutcome:
    """Pipeline result.

    Exit codes used by ``run_manifest_pipeline``:

    - 0: unconditional success for the reached terminal stage
    - 3: participant or reconstruction validation stopped the run
    - 4: official-result fact-check mismatch stopped the run
    - 5: the run reached export/finalize, but reconstruction reviews remain
    """

    exit_code: int
    stage: str
    work_dir: Path
    reused_stages: tuple[str, ...]


def _outputs_match(record: Mapping[str, Any] | None, input_hash: str) -> bool:
    if not record or record.get("inputHash") != input_hash:
        return False
    outputs = record.get("outputs", {})
    if not isinstance(outputs, Mapping) or not outputs:
        return False
    return all(
        Path(path).is_file() and sha256_file(path) == digest
        for path, digest in outputs.items()
    )


def _record_stage(
    state: dict[str, Any],
    *,
    state_path: Path,
    stage: str,
    input_hash: str,
    outputs: tuple[Path, ...],
) -> None:
    state["stages"][stage] = {
        "inputHash": input_hash,
        "outputs": {str(path): sha256_file(path) for path in outputs},
    }
    state["lastCompletedStage"] = stage
    write_json_atomic(state_path, state)


def run_manifest_pipeline(
    *,
    video_path: str | Path,
    manifest_path: str | Path,
    spec_path: str | Path,
    participants_path: str | Path,
    work_dir: str | Path,
    reference_path: str | Path | None = None,
    beam_config: BeamSearchConfig | None = None,
) -> RunOutcome:
    video_path = Path(video_path)
    manifest_path = Path(manifest_path)
    spec_path = Path(spec_path)
    participants_path = Path(participants_path)
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    config = beam_config or BeamSearchConfig()
    base_inputs = {
        "videoSha256": sha256_file(video_path),
        "manifestSha256": sha256_file(manifest_path),
        "specSha256": sha256_file(spec_path),
        "participantsSha256": sha256_file(participants_path),
        "beam": {
            "width": config.beam_width,
            "maximumExpanded": config.maximum_expanded_hypotheses_per_observation,
            "maximumRoundSeconds": config.maximum_reconstruction_seconds_per_round,
        },
    }
    base_hash = _fingerprint(base_inputs)
    state_path = root / "run_state.json"
    previous = read_json(state_path) if state_path.is_file() else {}
    state: dict[str, Any]
    if previous.get("inputHash") == base_hash:
        state = dict(previous)
        state["stages"] = dict(previous.get("stages", {}))
    else:
        state = {
            "schemaVersion": 1,
            "artifactType": "pipeline_run_state",
            "inputHash": base_hash,
            "inputs": base_inputs,
            "stages": {},
            "lastCompletedStage": None,
        }
        write_json_atomic(state_path, state)
    reused: list[str] = []

    manifest_payload = read_json(manifest_path)
    spec_payload = read_json(spec_path)
    participant_gate_path = root / "participant_gate.json"
    participant_gate_input = _fingerprint(
        {
            "participants": base_inputs["participantsSha256"],
            "manifest": base_inputs["manifestSha256"],
            "spec": base_inputs["specSha256"],
        }
    )
    if _outputs_match(
        state["stages"].get("participant-gate"), participant_gate_input
    ):
        participant_gate = read_json(participant_gate_path)
        reused.append("participant-gate")
    else:
        participant_gate = validate_participant_artifact(
            read_json(participants_path),
            spec=spec_payload,
            manifest=manifest_payload,
        )
        write_json_atomic(participant_gate_path, participant_gate)
        _record_stage(
            state,
            state_path=state_path,
            stage="participant-gate",
            input_hash=participant_gate_input,
            outputs=(participant_gate_path,),
        )
    if not participant_gate["gatePassed"]:
        state["status"] = "participant_identity_unresolved"
        write_json_atomic(state_path, state)
        return RunOutcome(3, "participant-gate", root, tuple(reused))

    reconstructed_path = root / "reconstructed.json"
    reconstruction_reviews_path = root / "review_queue.json"
    reconstruction_input = _fingerprint(
        {"manifest": base_inputs["manifestSha256"], "beam": base_inputs["beam"]}
    )
    if _outputs_match(state["stages"].get("reconstruct"), reconstruction_input):
        reconstructed = read_json(reconstructed_path)
        reused.append("reconstruct")
    else:
        reconstructed, reviews = reconstruct_manifest(manifest_payload, config=config)
        write_json_atomic(reconstructed_path, reconstructed)
        write_json_atomic(reconstruction_reviews_path, reviews)
        _record_stage(
            state,
            state_path=state_path,
            stage="reconstruct",
            input_hash=reconstruction_input,
            outputs=(reconstructed_path, reconstruction_reviews_path),
        )
    reconstruction_review_count = int(
        reconstructed.get("summary", {}).get("reviewRoundCount", 0)
    )
    state["reconstructionReviewRoundCount"] = reconstruction_review_count
    write_json_atomic(state_path, state)

    validation_path = root / "validation.json"
    validation_input = sha256_file(reconstructed_path)
    if _outputs_match(state["stages"].get("validate"), validation_input):
        validation = read_json(validation_path)
        reused.append("validate")
    else:
        validation = validate_reconstructed(reconstructed)
        write_json_atomic(validation_path, validation)
        _record_stage(
            state,
            state_path=state_path,
            stage="validate",
            input_hash=validation_input,
            outputs=(validation_path,),
        )
    if not validation.get("rawEligible"):
        state["status"] = "needs_review"
        write_json_atomic(state_path, state)
        return RunOutcome(3, "validate", root, tuple(reused))

    exports_dir = root / "exports"
    candidate_path = exports_dir / "candidate.json"
    candidate_evidence_path = exports_dir / "candidate.evidence.json"
    export_input = _fingerprint(
        {
            "spec": sha256_file(spec_path),
            "reconstructed": sha256_file(reconstructed_path),
            "validation": sha256_file(validation_path),
        }
    )
    if _outputs_match(state["stages"].get("export"), export_input):
        reused.append("export")
    else:
        candidate_path, candidate_evidence_path = export_reconstructed_game(
            spec=spec_payload,
            reconstructed=reconstructed,
            validation=validation,
            output_dir=exports_dir,
        )
        _record_stage(
            state,
            state_path=state_path,
            stage="export",
            input_hash=export_input,
            outputs=(candidate_path, candidate_evidence_path),
        )

    if reference_path is None:
        state["status"] = (
            "candidate_ready_with_reconstruction_reviews"
            if reconstruction_review_count > 0
            else "candidate_ready"
        )
        write_json_atomic(state_path, state)
        return RunOutcome(
            RECONSTRUCTION_REVIEWS_EXIT_CODE
            if reconstruction_review_count > 0
            else 0,
            "export",
            root,
            tuple(reused),
        )

    reference_path = Path(reference_path)
    fact_check_path = root / "fact_check.json"
    fact_reviews_path = root / "fact_check_review_queue.json"
    fact_input = _fingerprint(
        {
            "reconstructed": sha256_file(reconstructed_path),
            "candidate": sha256_file(candidate_path),
            "reference": sha256_file(reference_path),
        }
    )
    if _outputs_match(state["stages"].get("fact-check"), fact_input):
        report = read_json(fact_check_path)
        reused.append("fact-check")
    else:
        report, fact_reviews = build_fact_check(
            reconstructed_path=reconstructed_path,
            candidate_path=candidate_path,
            reference_path=reference_path,
        )
        write_json_atomic(fact_check_path, report)
        write_json_atomic(fact_reviews_path, fact_reviews)
        _record_stage(
            state,
            state_path=state_path,
            stage="fact-check",
            input_hash=fact_input,
            outputs=(fact_check_path, fact_reviews_path),
        )
    if not report["summary"]["outputGateOpen"]:
        state["status"] = "official_result_mismatch"
        write_json_atomic(state_path, state)
        return RunOutcome(4, "fact-check", root, tuple(reused))

    final_dir = root / "final"
    final_raw, final_evidence = finalize_fact_checked_candidate(
        report=report,
        candidate_path=candidate_path,
        evidence_path=candidate_evidence_path,
        output_dir=final_dir,
    )
    finalize_input = _fingerprint(
        {"report": sha256_file(fact_check_path), "candidate": sha256_file(candidate_path)}
    )
    _record_stage(
        state,
        state_path=state_path,
        stage="finalize",
        input_hash=finalize_input,
        outputs=(final_raw, final_evidence),
    )
    state["status"] = (
        "complete_with_reconstruction_reviews"
        if reconstruction_review_count > 0
        else "complete"
    )
    write_json_atomic(state_path, state)
    return RunOutcome(
        RECONSTRUCTION_REVIEWS_EXIT_CODE
        if reconstruction_review_count > 0
        else 0,
        "finalize",
        root,
        tuple(reused),
    )
