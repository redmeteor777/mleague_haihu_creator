from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from .artifacts import read_json, write_json_atomic
from .domain import ScheduleCard
from .errors import HaihuCreatorError
from .identity import resolve_identity
from .schedule import fetch_schedule_html, parse_schedule_html, schedule_url
from .scene_scan import scan_video
from .action_scan import scan_action_interval
from .round_observation import observe_frame_directory
from .beam_search import BeamSearchConfig
from .reconstruction_pipeline import reconstruct_manifest
from .hand_recognition import recognize_shot_index
from .hand_band import load_hierarchical_artifact
from .tile_classifier import (
    TileEmbeddingClassifier,
    TileExemplarClassifier,
    TileGlyphTemplateClassifier,
    TileNormalizedGlyphClassifier,
    TilePixelExemplarClassifier,
    TileTemplateClassifier,
)
from .tile_faces import VALID_CONCEALED_TILE_COUNTS
from .manifest_assembly import assemble_game_manifest, attach_river_evidence
from .river_tracking import (
    RiverFrame,
    RiverLayout,
    classify_river_tile_candidate,
    detect_river_changes_for_layout,
    scan_river_change_sequence,
)
from .validation import validate_reconstructed
from .export_pipeline import export_reconstructed_game
from .fact_check import build_fact_check, finalize_fact_checked_candidate
from .workflow import run_manifest_pipeline
from .season_profile import get_season_profile
from .teams import CANONICAL_TEAMS, require_team
from .video import probe_video
from .snapshot_pipeline import run_snapshot_pipeline, validate_snapshot_ledger
from .round_assignment import (
    assign_round_information,
    build_round_observations_from_scene_scan,
)
from .confidence_evaluation import build_confidence_evaluation
from .pipeline_stage_evaluation import build_pipeline_stage_evaluation
from .learned_tile_classifier import (
    TileHogColourSvmClassifier,
    train_hog_colour_svm,
)
from .prediction_diagnostics import PredictionDiagnosticRecorder
from .event_grouping import group_hand_events
from .nameplate_clustering import (
    classify_event_nameplates_from_prototypes,
    cluster_event_nameplates,
)
from .visible_count_tracking import track_visible_counts
from .dora_overlay import scan_dora_indicator_directory
from .meld_overlay import scan_meld_inset_directory
from .meld_inventory import build_meld_inventory
from .meld_content import extract_rectified_meld_contents
from .kan_evidence import build_kan_candidate_windows
from .river_action_scan import write_discard_action_candidates
from .automatic_river_scan import (
    write_automatic_discard_candidates,
    write_automatic_discard_motion_candidates,
)
from .participant_panel import (
    carry_forward_participant_identities,
    extract_opening_participants,
)
from .nameplate_training import (
    export_nameplate_training_candidates_from_file,
)
from .nameplate_pair_classifier import train_nameplate_pair_model
from .automatic_discard_evaluation import (
    write_automatic_discard_raw_evaluation,
)
from .discard_motion_evaluation import (
    write_discard_motion_timestamp_evaluation,
)
from .call_bracketing import (
    write_call_discard_brackets,
    write_discard_outcomes_with_calls,
)
from .later_river_confirmation import write_later_same_camera_river_changes
from .river_slot_occupancy import write_unresolved_river_slot_occupancy
from .draw_motion import (
    write_draw_motion_candidates,
    write_refined_missing_draw_motion_windows,
)
from .draw_pickup_evidence import write_draw_pickup_evidence
from .automatic_call_alignment import write_aligned_meld_turn_starts
from .automatic_discard_tile_evaluation import (
    write_automatic_discard_tile_predictions,
    write_automatic_discard_tile_raw_evaluation,
)
from .discard_tile_classifier_experiment import (
    write_diagnostic_discard_tile_classifier_evaluation,
    write_diagnostic_discard_tile_classifier_predictions,
)
from .river_action_refinement import write_refined_boundary_action_candidates
from .turn_timeline import (
    attach_turn_observations,
    build_turn_timeline,
    compare_turn_timeline_with_reference,
)
from .training_candidate_extraction import (
    extract_diverse_tile_training_candidates,
    extract_diverse_tile_segment_wave,
    extract_hand_tile_training_candidates,
    filter_single_tile_training_candidates,
    merge_diverse_tile_training_candidate_sets,
)


def _year_month(value: str) -> tuple[int, int]:
    try:
        parsed = date.fromisoformat(value + "-01")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected YYYY-MM") from exc
    return parsed.year, parsed.month


def _cmd_schedule_fetch(args: argparse.Namespace) -> int:
    profile = get_season_profile(args.season)
    year, month = args.month
    url = schedule_url(profile, year, month)
    html, fetched_at = fetch_schedule_html(url, timeout_seconds=args.timeout)
    cards = parse_schedule_html(
        html, profile=profile, source_url=url, fetched_at=fetched_at
    )
    payload = {
        "schemaVersion": 1,
        "season": profile.season,
        "yearMonth": f"{year:04d}-{month:02d}",
        "sourceUrl": url,
        "fetchedAt": fetched_at,
        "cards": [card.to_dict() for card in cards],
    }
    write_json_atomic(args.output, payload)
    print(f"wrote {len(cards)} schedule cards: {args.output}")
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    source = probe_video(args.video, calculate_hash=not args.skip_hash)
    payload = {"schemaVersion": 1, **source.to_dict()}
    output = Path(args.output) if args.output else Path("work") / source.sha256[:16] / "source.json"
    if args.skip_hash and args.output is None:
        raise HaihuCreatorError("--output is required when --skip-hash is used")
    write_json_atomic(output, payload)
    print(f"wrote video metadata: {output}")
    return 0


def _cmd_snapshot_run(args: argparse.Namespace) -> int:
    run = run_snapshot_pipeline(
        args.video,
        args.output_root,
        start_seconds=args.start_seconds,
        end_seconds=args.end_seconds,
        fps=args.fps,
        width=args.width,
        round_id=args.round_id,
        force=args.force,
    )
    print(f"snapshot run: {run.run_id}")
    print(f"images: {run.image_dir}")
    print(f"ledger: {run.ledger_path}")
    return 0


def _cmd_snapshot_validate(args: argparse.Namespace) -> int:
    result = validate_snapshot_ledger(args.ledger)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 3


def _cmd_assign_round(args: argparse.Namespace) -> int:
    result = assign_round_information(args.ledger, args.observations, audit_path=args.audit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_assign_round_from_scenes(args: argparse.Namespace) -> int:
    observations = build_round_observations_from_scene_scan(
        args.scenes,
        time_offset=args.time_offset,
        end_time=args.end_time,
    )
    temporary = Path(args.audit).with_suffix(".observations.json")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(observations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        result = assign_round_information(args.ledger, temporary, audit_path=args.audit)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_identify(args: argparse.Namespace) -> int:
    profile = get_season_profile(args.season)
    schedule = read_json(args.schedule)
    cards = [ScheduleCard.from_dict(item) for item in schedule["cards"]]
    identity = resolve_identity(
        profile=profile,
        series=args.series,
        game_date=date.fromisoformat(args.date),
        match_number=args.match_number,
        observed_teams=args.team,
        cards=cards,
    )
    write_json_atomic(args.output, {"schemaVersion": 1, **identity.to_dict()})
    print(identity.game_id)
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    broadcast_profile = (
        get_season_profile(args.season).broadcast_vision
        if args.season is not None
        else None
    )
    result = scan_video(
        args.video,
        args.output_dir,
        width=args.width,
        force=args.force,
        player_panel_score_rois=(
            broadcast_profile.player_panel_score_rois
            if broadcast_profile is not None
            else None
        ),
        player_panel_accent_rois=(
            broadcast_profile.player_panel_accent_rois
            if broadcast_profile is not None
            else None
        ),
        minimum_panel_presence_score=(
            broadcast_profile.minimum_panel_presence_score
            if broadcast_profile is not None
            else 0.80
        ),
        minimum_player_panel_accent_fraction=(
            broadcast_profile.minimum_player_panel_accent_fraction
            if broadcast_profile is not None
            else 0.20
        ),
        minimum_table_green_fraction=(
            broadcast_profile.minimum_table_green_fraction
            if broadcast_profile is not None
            else 0.18
        ),
        minimum_panel_table_green_fraction=(
            broadcast_profile.minimum_panel_table_green_fraction
            if broadcast_profile is not None
            else 0.08
        ),
        minimum_table_green_grid_coverage=(
            broadcast_profile.minimum_table_green_grid_coverage
            if broadcast_profile is not None
            else 0.50
        ),
    )
    print(f"wrote scene index: {result}")
    return 0


def _cmd_scan_action_interval(args: argparse.Namespace) -> int:
    profile_identity_roi = None
    broadcast_profile = None
    if args.season is not None:
        broadcast_profile = get_season_profile(args.season).broadcast_vision
        profile_identity_roi = broadcast_profile.identity_roi
    result = scan_action_interval(
        args.video,
        args.output_dir,
        round_id=args.round_id,
        start_seconds=args.start_seconds,
        end_seconds=args.end_seconds,
        fps=args.fps,
        width=args.width,
        force=args.force,
        cut_threshold=args.cut_threshold,
        camera_class_threshold=args.camera_class_threshold,
        identity_cut_roi=(
            tuple(args.identity_cut_roi)
            if args.identity_cut_roi is not None
            else profile_identity_roi
        ),
        camera_class_roi=(
            broadcast_profile.camera_class_roi
            if broadcast_profile is not None
            else None
        ),
        camera_class_ignore_rois=(
            broadcast_profile.camera_class_ignore_rois
            if broadcast_profile is not None
            else ()
        ),
        identity_cut_threshold=args.identity_cut_threshold,
        player_panel_score_rois=(
            broadcast_profile.player_panel_score_rois
            if broadcast_profile is not None
            else None
        ),
        player_panel_accent_rois=(
            broadcast_profile.player_panel_accent_rois
            if broadcast_profile is not None
            else None
        ),
        minimum_panel_presence_score=(
            broadcast_profile.minimum_panel_presence_score
            if broadcast_profile is not None
            else 0.80
        ),
        minimum_player_panel_accent_fraction=(
            broadcast_profile.minimum_player_panel_accent_fraction
            if broadcast_profile is not None
            else 0.20
        ),
        minimum_table_green_fraction=(
            broadcast_profile.minimum_table_green_fraction
            if broadcast_profile is not None
            else 0.18
        ),
        minimum_panel_table_green_fraction=(
            broadcast_profile.minimum_panel_table_green_fraction
            if broadcast_profile is not None
            else 0.08
        ),
        minimum_table_green_grid_coverage=(
            broadcast_profile.minimum_table_green_grid_coverage
            if broadcast_profile is not None
            else 0.50
        ),
    )
    print(f"wrote action scan index: {result}")
    return 0


def _cmd_extract_opening_participants(args: argparse.Namespace) -> int:
    profile = get_season_profile(args.season).broadcast_vision
    result = extract_opening_participants(
        args.input,
        args.output,
        args.evidence_dir,
        profile=profile,
        candidate_teams=(
            tuple(require_team(team) for team in args.team)
            if args.team
            else CANONICAL_TEAMS
        ),
        maximum_frames=args.maximum_frames,
        minimum_frame_gap_seconds=args.minimum_frame_gap_seconds,
    )
    payload = read_json(result)
    print(
        f"opening participants: {payload['status']} "
        f"({len(payload['players'])} slots): {result}"
    )
    return 0 if payload["gatePassed"] else 3


def _cmd_carry_forward_participants(args: argparse.Namespace) -> int:
    payload = carry_forward_participant_identities(
        read_json(args.previous), read_json(args.current)
    )
    write_json_atomic(args.output, payload)
    print(
        f"carried participants: {payload['status']} "
        f"({len(payload['players'])} slots): {args.output}"
    )
    return 0 if payload["gatePassed"] else 3


def _cmd_detect_automatic_discards(args: argparse.Namespace) -> int:
    action_index = read_json(args.input)
    participants = read_json(args.participants)
    next_round_participants = (
        read_json(args.next_round_participants)
        if args.next_round_participants
        else None
    )
    profile = get_season_profile(args.season).broadcast_vision
    result = write_automatic_discard_candidates(
        action_index,
        action_index_path=args.input,
        participants=participants,
        next_round_participants=next_round_participants,
        identity_evidence_dir=args.identity_evidence_dir,
        profile=profile,
        output_path=args.output,
        minimum_changed_pixels=args.minimum_changed_pixels,
        maximum_frame_gap=args.maximum_frame_gap,
        motion_threshold=args.motion_threshold,
    )
    payload = read_json(result)
    if payload["summary"]["status"] == "failed":
        print(
            "automatic discard detection failed: "
            f"{payload['summary']['reason']}: {result}"
        )
        return 3
    print(
        "wrote "
        f"{payload['summary']['candidateCount']} automatic discard candidates "
        f"from camera classes "
        f"{payload['automaticSelection']['selectedCameraClasses']}: {result}"
    )
    return 0


def _cmd_detect_automatic_discard_motions(args: argparse.Namespace) -> int:
    action_index = read_json(args.input)
    profile = get_season_profile(args.season).broadcast_vision
    result = write_automatic_discard_motion_candidates(
        action_index,
        action_index_path=args.input,
        profile=profile,
        output_path=args.output,
        minimum_changed_pixels=args.minimum_changed_pixels,
        maximum_frame_gap=args.maximum_frame_gap,
        motion_threshold=args.motion_threshold,
    )
    payload = read_json(result)
    if payload["summary"]["status"] == "failed":
        print(
            "automatic discard-motion detection failed: "
            f"{payload['summary']['reason']}: {result}"
        )
        return 3
    print(
        "wrote "
        f"{payload['summary']['candidateCount']} automatic discard-motion "
        f"candidates from camera classes "
        f"{payload['automaticSelection']['selectedCameraClasses']}: {result}"
    )
    return 0


def _cmd_compare_discard_motion_timestamps(args: argparse.Namespace) -> int:
    result = write_discard_motion_timestamp_evaluation(
        read_json(args.input),
        read_json(args.reference),
        args.output,
        maximum_delta_seconds=args.maximum_delta_seconds,
    )
    payload = read_json(result)
    comparison = payload["comparison"]
    print(
        f"diagnostic motion comparison: {payload['status']}; "
        f"count={payload['automatic']['eventCount']}/"
        f"{payload['reference']['discardCount']}, within tolerance="
        f"{comparison['orderedWithinToleranceCount']}: {result}"
    )
    return 0 if payload["status"] == "diagnostic_match" else 3


def _cmd_bracket_calls(args: argparse.Namespace) -> int:
    result = write_call_discard_brackets(
        read_json(args.discards),
        read_json(args.meld_insets),
        args.output,
    )
    payload = read_json(result)
    summary = payload["summary"]
    print(
        f"bracketed {summary['bracketedCount']}/"
        f"{summary['meldStateCount']} automatic meld transitions: {result}"
    )
    return 0 if summary["unresolvedCount"] == 0 else 3


def _cmd_attach_call_outcomes(args: argparse.Namespace) -> int:
    result = write_discard_outcomes_with_calls(
        read_json(args.discards),
        read_json(args.call_brackets),
        args.output,
    )
    payload = read_json(result)
    summary = payload["callOutcomeSummary"]
    print(
        f"resolved {summary['resolvedOutcomeCount']}/"
        f"{summary['eventCount']} discard outcomes; "
        f"{summary['callExplainedCount']} explained by calls: {result}"
    )
    return 0 if summary["unresolvedOutcomeCount"] == 0 else 3


def _cmd_find_later_river_changes(args: argparse.Namespace) -> int:
    profile = get_season_profile(args.season).broadcast_vision
    result = write_later_same_camera_river_changes(
        read_json(args.discards),
        read_json(args.action_index),
        discard_artifact_path=args.discards,
        action_index_path=args.action_index,
        layout=RiverLayout(
            change_roi=profile.river_roi,
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        ),
        output_path=args.output,
        minimum_changed_pixels=args.minimum_changed_pixels,
        maximum_revisit_seconds=args.maximum_revisit_seconds,
        minimum_registration_score=args.minimum_registration_score,
    )
    payload = read_json(result)
    summary = payload["summary"]
    print(
        f"later-river candidates: {summary['singleChangeCandidateCount']}/"
        f"{summary['inputUnresolvedCount']} single changes: {result}"
    )
    return 0


def _cmd_track_river_slot_occupancy(args: argparse.Namespace) -> int:
    profile = get_season_profile(args.season).broadcast_vision
    result = write_unresolved_river_slot_occupancy(
        read_json(args.discards),
        read_json(args.action_index),
        discard_artifact_path=args.discards,
        action_index_path=args.action_index,
        layout=RiverLayout(
            change_roi=profile.river_roi,
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        ),
        output_path=args.output,
    )
    summary = read_json(result)["summary"]
    print(
        "river-slot occupancy observations: "
        f"{summary['slotOccupancyIncreaseObservedCount']}/"
        f"{summary['inputUnresolvedCount']}; "
        f"still unresolved={summary['stillUnresolvedCount']}: {result}"
    )
    return 0


def _cmd_detect_draw_motions(args: argparse.Namespace) -> int:
    result = write_draw_motion_candidates(
        read_json(args.action_index),
        action_index_path=args.action_index,
        discard_motions=read_json(args.discards),
        call_brackets=read_json(args.call_brackets),
        terminal_kind=args.terminal_kind,
        output_path=args.output,
        motion_threshold=args.motion_threshold,
    )
    payload = read_json(result)
    summary = payload["summary"]
    print(
        f"draw-motion candidates: {summary['candidateCount']}/"
        f"{summary['expectedWindowCount']} windows; "
        f"missing={summary['missedWindowCount']}: {result}"
    )
    return 0 if summary["missedWindowCount"] == 0 else 3


def _cmd_refine_draw_motions(args: argparse.Namespace) -> int:
    result = write_refined_missing_draw_motion_windows(
        args.video,
        read_json(args.input),
        output_dir=args.output_dir,
        output_path=args.output,
        fps=args.fps,
        width=args.width,
        motion_threshold=args.motion_threshold,
        cut_threshold=args.cut_threshold,
        force=args.force,
    )
    summary = read_json(result)["summary"]
    print(
        f"refined draw-motion candidates: "
        f"{summary['recoveredCandidateCount']}/"
        f"{summary['inputMissedWindowCount']}; "
        f"unresolved={summary['unresolvedWindowCount']}: {result}"
    )
    return 0 if summary["unresolvedWindowCount"] == 0 else 3


def _cmd_classify_draw_pickup_evidence(args: argparse.Namespace) -> int:
    result = write_draw_pickup_evidence(
        read_json(args.coarse),
        read_json(args.refined),
        coarse_image_root=args.coarse_image_root,
        refined_image_root=args.refined_image_root,
        output_path=args.output,
    )
    summary = read_json(result)["summary"]
    print(
        f"draw pickup evidence: strong candidates="
        f"{summary['strongPickupCandidateCount']}/"
        f"{summary['motionCandidateCount']}; promotable=0: {result}"
    )
    return 0


def _cmd_export_nameplate_training_candidates(
    args: argparse.Namespace,
) -> int:
    result = export_nameplate_training_candidates_from_file(
        args.input,
        args.output_root,
        match_id=args.match_id,
        source_root=args.source_root,
        minimum_time_gap_seconds=args.minimum_time_gap_seconds,
        maximum_per_plate=args.maximum_per_plate,
    )
    payload = read_json(result)
    print(
        f"exported {payload['candidateCount']} nameplate review candidates "
        f"{payload['perPlateCandidateCount']}: {result}"
    )
    return 0


def _cmd_train_nameplate_pair_model(args: argparse.Namespace) -> int:
    summary = train_nameplate_pair_model(
        args.root,
        args.output,
        maximum_pairs_per_label_per_match=(
            args.maximum_pairs_per_label_per_match
        ),
    )
    print(
        "trained nameplate same/different model: "
        f"{summary['samePairCount']} same / "
        f"{summary['differentPairCount']} different pairs: "
        f"{summary['output']}"
    )
    return 0


def _cmd_compare_automatic_discards(args: argparse.Namespace) -> int:
    result = write_automatic_discard_raw_evaluation(
        read_json(args.input),
        read_json(args.raw),
        args.output,
        reference_round_id=args.reference_round_id,
    )
    payload = read_json(result)
    comparison = payload["comparison"]
    print(
        "automatic discard evaluation: "
        f"{comparison['actorSequenceExactCount']}/"
        f"{comparison['actorSequenceTotal']} actor sequence exact; "
        f"status={payload['status']}: {result}"
    )
    return 0 if payload["status"] == "exact_match" else 3


def _cmd_align_automatic_calls(args: argparse.Namespace) -> int:
    profile = get_season_profile(args.season).broadcast_vision
    result = write_aligned_meld_turn_starts(
        read_json(args.discards),
        read_json(args.melds),
        profile=profile,
        output_path=args.output,
    )
    payload = read_json(result)
    summary = payload["summary"]
    print(
        f"aligned {summary['callStartCount']}/"
        f"{summary['meldStateCount']} meld states to discard turns: {result}"
    )
    return 0 if summary["status"] == "inferred" else 3


def _cmd_classify_automatic_discard_tiles(args: argparse.Namespace) -> int:
    result = write_automatic_discard_tile_predictions(
        read_json(args.input),
        automatic_path=args.input,
        template_dir=args.template_dir,
        output_path=args.output,
        limit=args.limit,
    )
    summary = read_json(result)["summary"]
    print(
        f"classified {summary['classifiedCount']}/"
        f"{summary['discardCount']} automatic discard tiles: {result}"
    )
    return 0 if summary["classifiedCount"] else 3


def _cmd_compare_automatic_discard_tiles(args: argparse.Namespace) -> int:
    result = write_automatic_discard_tile_raw_evaluation(
        read_json(args.input),
        read_json(args.raw),
        args.output,
        reference_round_id=args.reference_round_id,
    )
    payload = read_json(result)
    values = ", ".join(
        f"{name}={metric['top1ExactCount']}/{metric['classifiedCount']}"
        for name, metric in payload["metrics"].items()
    )
    print(f"automatic discard tile evaluation: {values}: {result}")
    return 0


def _cmd_classify_discard_tile_classifiers_diagnostic(
    args: argparse.Namespace,
) -> int:
    result = write_diagnostic_discard_tile_classifier_predictions(
        read_json(args.input),
        automatic_path=args.input,
        template_dir=args.template_dir,
        model_path=args.model,
        output_path=args.output,
        limit=args.limit,
    )
    summary = read_json(result)["summary"]
    print(
        f"diagnostic discard classifiers: {summary['classifiedCount']}/"
        f"{summary['discardCount']} rows classified: {result}"
    )
    return 0


def _cmd_compare_discard_tile_classifiers_diagnostic(
    args: argparse.Namespace,
) -> int:
    result = write_diagnostic_discard_tile_classifier_evaluation(
        read_json(args.input),
        read_json(args.raw),
        args.output,
        reference_round_id=args.reference_round_id,
    )
    print(f"diagnostic discard classifier comparison: {result}")
    return 0


def _cmd_extract_tile_training_candidates(args: argparse.Namespace) -> int:
    def progress(frame_count: int, candidate_count: int) -> None:
        print(
            f"sampled={frame_count} tile_candidates={candidate_count}",
            flush=True,
        )

    summary = extract_hand_tile_training_candidates(
        args.video,
        args.output_dir,
        sample_fps=args.fps,
        output_width=args.width,
        minimum_hand_score=args.minimum_hand_score,
        minimum_geometry_score=args.minimum_geometry_score,
        maximum_count_residual=args.maximum_count_residual,
        minimum_patch_sharpness=args.minimum_patch_sharpness,
        minimum_patch_light_fraction=args.minimum_patch_light_fraction,
        workers=args.workers,
        start_seconds=args.start_seconds,
        append=args.append,
        progress=progress,
    )
    print(
        f"wrote {summary['counts']['individualTileCandidates']} unlabelled "
        f"tile candidates from {summary['counts']['rectifiedHandRows']} rows: "
        f"{summary['outputDirectory']}"
    )
    return 0 if summary["counts"]["individualTileCandidates"] else 3


def _cmd_filter_single_tile_training_candidates(
    args: argparse.Namespace,
) -> int:
    summary = filter_single_tile_training_candidates(
        args.input_dir,
        args.output_dir,
        minimum_timestamp_seconds=args.minimum_timestamp_seconds,
        lateral_crop_fraction=args.lateral_crop_fraction,
    )
    print(
        f"wrote {summary['counts']['acceptedSingleTileCandidates']} "
        f"single-tile candidates: {summary['outputDirectory']}"
    )
    return 0 if summary["counts"]["acceptedSingleTileCandidates"] else 3


def _cmd_extract_diverse_tile_training_candidates(
    args: argparse.Namespace,
) -> int:
    video_dir = Path(args.video_dir)
    extensions = {".mp4", ".mkv", ".mov", ".ts", ".avi", ".webm"}
    videos = sorted(
        value
        for value in video_dir.rglob("*")
        if value.is_file() and value.suffix.lower() in extensions
    )
    if args.include_name:
        included = set(args.include_name)
        videos = [value for value in videos if value.name in included]
    if args.batch_count is not None:
        if not 0 <= args.batch_index < args.batch_count:
            raise ValueError("--batch-index must be smaller than --batch-count")
        videos = [
            value
            for index, value in enumerate(videos)
            if index % args.batch_count == args.batch_index
        ]

    def progress(frame_count: int, candidate_count: int) -> None:
        print(
            f"sampled={frame_count} diverse_candidates={candidate_count}",
            flush=True,
        )

    summary = extract_diverse_tile_training_candidates(
        videos,
        args.output_dir,
        interval_seconds=args.interval_seconds,
        output_width=args.width,
        duplicate_window_seconds=args.duplicate_window_seconds,
        maximum_hash_distance=args.maximum_hash_distance,
        maximum_candidates_per_timestamp=args.maximum_per_timestamp,
        segment_start_seconds=args.segment_start_seconds,
        segment_end_seconds=args.segment_end_seconds,
        candidate_selection_mode=args.candidate_selection_mode,
        progress=progress,
    )
    print(
        f"wrote {summary['counts']['acceptedCandidates']} candidates from "
        f"{summary['counts']['sourceVideos']} videos: "
        f"{summary['outputDirectory']}"
    )
    return 0 if summary["counts"]["acceptedCandidates"] else 3


def _cmd_merge_diverse_tile_training_candidates(
    args: argparse.Namespace,
) -> int:
    summary = merge_diverse_tile_training_candidate_sets(
        args.source_dirs,
        args.output_dir,
    )
    print(
        f"merged {summary['counts']['acceptedCandidates']} candidates from "
        f"{summary['counts']['sourceVideos']} videos: "
        f"{summary['outputDirectory']}"
    )
    return 0


def _cmd_extract_diverse_tile_segment_wave(args: argparse.Namespace) -> int:
    video_dir = Path(args.video_dir)
    extensions = {".mp4", ".mkv", ".mov", ".ts", ".avi", ".webm"}
    videos = sorted(
        value
        for value in video_dir.rglob("*")
        if value.is_file() and value.suffix.lower() in extensions
    )
    if args.catalog_csv:
        with Path(args.catalog_csv).open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            catalog_names = {
                row["video_filename"]
                for row in csv.DictReader(handle)
                if row.get("dataset_split") == "train"
            }
        videos = [value for value in videos if value.name in catalog_names]
        missing = catalog_names - {value.name for value in videos}
        if missing:
            raise FileNotFoundError(
                f"catalog videos missing from directory: {sorted(missing)}"
            )
    while True:
        result = extract_diverse_tile_segment_wave(
            videos,
            args.staging_dir,
            segment_seconds=args.segment_seconds,
            workers=args.workers,
            interval_seconds=args.interval_seconds,
            output_width=args.width,
            duplicate_window_seconds=args.duplicate_window_seconds,
            maximum_hash_distance=args.maximum_hash_distance,
            maximum_candidates_per_timestamp=args.maximum_per_timestamp,
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if result["allComplete"] or not args.run_until_complete:
            break
    return 0


def _cmd_detect_discard_actions(args: argparse.Namespace) -> int:
    action_index = read_json(args.input)
    layout = RiverLayout(
        change_roi=tuple(args.roi),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
        exclusions=tuple(tuple(value) for value in args.exclude),
        reject_roi_border=args.reject_roi_border,
    )
    result = write_discard_action_candidates(
        action_index,
        action_index_path=args.input,
        layouts={args.camera_class: layout},
        output_path=args.output,
        minimum_changed_pixels=args.minimum_changed_pixels,
        maximum_frame_gap=args.maximum_frame_gap,
        motion_threshold=args.motion_threshold,
        one_candidate_per_shot=not args.all_motion_episodes,
        retain_motion_only=not args.persistent_tile_only,
    )
    payload = read_json(result)
    print(
        f"wrote {payload['summary']['candidateCount']} discard action candidates: "
        f"{result}"
    )
    return 0 if payload["events"] else 3


def _cmd_refine_discard_actions(args: argparse.Namespace) -> int:
    coarse = read_json(args.input)
    camera_classes = args.camera_class or sorted(
        {
            int(value["cameraClass"])
            for value in coarse.get("events", [])
            if value.get("cameraClass") is not None
        }
    )
    layout = RiverLayout(
        change_roi=tuple(args.roi),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )
    path = write_refined_boundary_action_candidates(
        args.video,
        coarse,
        layouts={value: layout for value in camera_classes},
        output_dir=args.output_dir,
        output_path=args.output,
        fps=args.fps,
        width=args.width,
        padding_seconds=args.padding_seconds,
        cut_threshold=args.cut_threshold,
        motion_threshold=args.motion_threshold,
        maximum_quiet_gap=args.maximum_quiet_gap,
        minimum_changed_pixels=args.minimum_changed_pixels,
        force=args.force,
    )
    payload = read_json(path)
    summary = payload["refinementSummary"]
    print(
        "refined "
        f"{summary['requestedCount']} boundary candidates; "
        f"{summary['upgradedToCompleteEvidenceCount']} complete, "
        f"{summary['unresolvedCount']} unresolved: {path}"
    )
    return 0 if summary["upgradedToCompleteEvidenceCount"] else 3


def _cmd_observe_round(args: argparse.Namespace) -> int:
    frames_dir = Path(args.frames_dir)
    frames = list(frames_dir.glob(args.pattern))
    if not frames:
        raise HaihuCreatorError(
            f"no frames matched {args.pattern!r} in {frames_dir}"
        )
    output = Path(args.output)
    payload = observe_frame_directory(
        frames,
        root=output.parent,
        start_seconds=args.start_seconds,
        fps=args.fps,
        minimum_score=args.minimum_hand_score,
        maximum_frame_gap=args.maximum_frame_gap,
        cut_threshold=args.cut_threshold,
        hand_change_threshold=args.hand_change_threshold,
    )
    write_json_atomic(output, payload)
    print(
        f"wrote {payload['shotCount']} hand shots from "
        f"{payload['observationCount']} observations: {output}"
    )
    return 3 if payload["shotCount"] else 0


def _cmd_detect_dora_increases(args: argparse.Namespace) -> int:
    frames_dir = Path(args.frames_dir)
    frames = sorted(frames_dir.glob(args.pattern))
    if not frames:
        raise HaihuCreatorError(
            f"no frames matched {args.pattern!r} in {frames_dir}"
        )
    payload = scan_dora_indicator_directory(
        frames,
        start_seconds=args.start_seconds,
        fps=args.fps,
        initial_count=args.initial_count,
    )
    write_json_atomic(args.output, payload)
    count = len(payload["increases"])
    print(f"wrote {count} dora indicator increase candidates: {args.output}")
    return 0 if count else 3


def _cmd_detect_meld_insets(args: argparse.Namespace) -> int:
    frames_dir = Path(args.frames_dir)
    frames = sorted(frames_dir.glob(args.pattern))
    if not frames:
        raise HaihuCreatorError(
            f"no frames matched {args.pattern!r} in {frames_dir}"
        )
    payload = scan_meld_inset_directory(
        frames,
        start_seconds=args.start_seconds,
        fps=args.fps,
    )
    write_json_atomic(args.output, payload)
    count = len(payload["observations"])
    print(f"wrote {count} meld inset observations: {args.output}")
    return 0 if count else 3


def _cmd_build_meld_inventory(args: argparse.Namespace) -> int:
    payload = build_meld_inventory(
        read_json(args.observations),
        minimum_stable_observations=args.minimum_stable_observations,
        fine_scan_padding_seconds=args.fine_scan_padding_seconds,
    )
    write_json_atomic(args.output, payload)
    print(
        f"wrote {payload['summary']['eventCount']} meld inventory events "
        f"and {payload['summary']['anomalyCount']} anomalies: {args.output}"
    )
    return 0 if payload["events"] else 3


def _cmd_extract_meld_contents(args: argparse.Namespace) -> int:
    payload = extract_rectified_meld_contents(
        read_json(args.insets), output_dir=args.output_dir
    )
    write_json_atomic(args.output, payload)
    print(
        f"wrote {payload['summary']['contentStateCount']} rectified meld contents: "
        f"{args.output}"
    )
    return 0 if payload["observations"] else 3


def _cmd_build_kan_windows(args: argparse.Namespace) -> int:
    payload = build_kan_candidate_windows(
        read_json(args.dora),
        read_json(args.meld_insets),
        lookback_seconds=args.lookback_seconds,
        followup_seconds=args.followup_seconds,
    )
    write_json_atomic(args.output, payload)
    print(f"wrote {len(payload['windows'])} kan candidate windows: {args.output}")
    return 0 if payload["windows"] else 3


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    manifest = read_json(args.input)
    config = BeamSearchConfig(
        beam_width=args.beam_width,
        maximum_expanded_hypotheses_per_observation=args.maximum_expanded,
        maximum_reconstruction_seconds_per_round=args.maximum_round_seconds,
        discard_evidence_mismatch_penalty=args.discard_evidence_mismatch_penalty,
    )
    reconstructed, reviews = reconstruct_manifest(manifest, config=config)
    write_json_atomic(args.output, reconstructed)
    review_output = (
        Path(args.review_output)
        if args.review_output
        else Path(args.output).with_name("review_queue.json")
    )
    write_json_atomic(review_output, reviews)
    review_count = len(reviews["items"])
    print(
        f"wrote {len(reconstructed['rounds'])} reconstructed rounds "
        f"and {review_count} reviews: {args.output}"
    )
    return 3 if review_count else 0


def _parse_color_maps(values: list[str]) -> dict[str, tuple[int, ...]]:
    result: dict[str, tuple[int, ...]] = {}
    for value in values:
        try:
            color, slots_text = value.split("=", 1)
            slots = tuple(int(item) for item in slots_text.split(","))
        except ValueError as exc:
            raise ValueError("--color-map must use COLOR=SLOT[,SLOT]") from exc
        if not color or not slots or any(slot not in range(4) for slot in slots):
            raise ValueError("--color-map player slots must be from 0 to 3")
        result[color] = slots
    return result


def _build_tile_classifier(args: argparse.Namespace):
    if args.classifier == "hog-colour-svm":
        model = getattr(args, "model", None)
        if not model:
            raise ValueError("--model is required for hog-colour-svm")
        return TileHogColourSvmClassifier(
            model,
            require_provenance=True,
        )
    if args.calibration_dir:
        if args.classifier == "exemplar-pixel":
            return TilePixelExemplarClassifier(args.calibration_dir)
        return TileExemplarClassifier(args.calibration_dir)
    if args.classifier in {"exemplar-embedding", "exemplar-pixel"}:
        raise ValueError(f"--calibration-dir is required for {args.classifier}")
    if not args.templates:
        raise ValueError("--templates is required without --calibration-dir")
    if args.classifier == "embedding":
        return TileEmbeddingClassifier(args.templates)
    if args.classifier == "glyph":
        return TileGlyphTemplateClassifier(args.templates)
    if args.classifier == "template":
        return TileTemplateClassifier(args.templates)
    return TileNormalizedGlyphClassifier(args.templates)


def _cmd_recognize(args: argparse.Namespace) -> int:
    shot_path = Path(args.shots)
    shot_index = read_json(shot_path)
    classifier = _build_tile_classifier(args)
    diagnostic_recorder = None
    if args.diagnostic_dir:
        diagnostic_recorder = PredictionDiagnosticRecorder(
            classifier, args.diagnostic_dir
        )
        classifier = diagnostic_recorder
    counts = tuple(args.count or VALID_CONCEALED_TILE_COUNTS)
    hand_band_artifact = (
        load_hierarchical_artifact(args.hand_band_model)
        if args.hand_band_model
        else None
    )
    selected_shot_ids = list(args.shot_id)
    if args.exclude_recognition:
        excluded = {
            str(value["observationRef"])
            for path in args.exclude_recognition
            for value in read_json(path).get("observations", [])
        }
        source_ids = selected_shot_ids or [
            str(value["shotId"]) for value in shot_index.get("shots", [])
        ]
        selected_shot_ids = [value for value in source_ids if value not in excluded]
        if not selected_shot_ids:
            raise ValueError("all requested shots already exist in excluded recognitions")
    artifact, reviews = recognize_shot_index(
        shot_index,
        root=Path(args.root) if args.root else shot_path.parent,
        classifier=classifier,
        expected_tile_counts=counts,
        color_to_players=_parse_color_maps(args.color_map),
        shot_limit=args.limit_shots,
        shot_ids=selected_shot_ids,
        round_id=args.round_id,
        tile_candidate_limit=args.tile_candidate_limit,
        hand_candidate_limit=args.hand_candidate_limit,
        minimum_alignment_score=args.minimum_alignment_score,
        temporal_alignment=args.temporal_alignment,
        diagnostic_dir=args.diagnostic_dir,
        hand_band_artifact=hand_band_artifact,
    )
    if diagnostic_recorder is not None:
        artifact["predictionDiagnostics"] = diagnostic_recorder.finalize()
    write_json_atomic(args.output, artifact)
    review_output = (
        Path(args.review_output)
        if args.review_output
        else Path(args.output).with_name("recognition_review_queue.json")
    )
    write_json_atomic(review_output, reviews)
    review_count = len(reviews["items"])
    print(
        f"wrote {artifact['summary']['observationCount']} hand observations "
        f"and {review_count} reviews: {args.output}"
    )
    return 3 if review_count else 0


def _cmd_train_hand_tile_classifier(args: argparse.Namespace) -> int:
    summary = train_hog_colour_svm(args.root, args.output)
    print(
        f"trained {summary['sampleCount']} samples / "
        f"{summary['classCount']} classes: {args.output}"
    )
    return 0


def _read_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _cmd_observe_river(args: argparse.Namespace) -> int:
    before = _read_rgb(args.before)
    after = _read_rgb(args.after)
    confirmation = _read_rgb(args.confirmation)
    layout = RiverLayout(
        change_roi=tuple(args.roi),
        patch_padding=tuple(args.patch_padding),
        patch_padding_variants=tuple(tuple(value) for value in args.patch_padding_variant),
        exclusions=tuple(tuple(value) for value in args.exclude),
        reject_roi_border=args.reject_roi_border,
    )
    changes = detect_river_changes_for_layout(
        before,
        after,
        layout,
        confirmation_rgb=confirmation,
        minimum_changed_pixels=args.minimum_changed_pixels,
    )
    classifier = _build_tile_classifier(args)
    classified = [
        classify_river_tile_candidate(
            confirmation,
            value,
            layout,
            classifier,
            limit=args.tile_candidate_limit,
        )
        for value in changes
    ]
    observations = []
    for index, value in enumerate(classified):
        observation_ref = (
            args.observation_ref
            if len(classified) == 1
            else f"{args.observation_ref}-river-{index + 1:02d}"
        )
        observations.append(
            {
                "observationRef": observation_ref,
                "discardCandidates": value.discard_candidates(
                    temperature=args.score_temperature
                ),
                "sourceFrames": [args.before, args.after, args.confirmation],
                "changeCandidate": value.change.to_dict(),
                "patchBoxes": [list(box) for box in value.patch_boxes],
                "predictions": [
                    {
                        "tile": prediction.code,
                        "score": round(prediction.score, 6),
                        "quarterTurns": prediction.quarter_turns,
                    }
                    for prediction in value.predictions
                ],
            }
        )
    classification_margin = None
    if len(classified) == 1 and len(classified[0].predictions) >= 2:
        classification_margin = (
            classified[0].predictions[1].score
            - classified[0].predictions[0].score
        )
    inferred = (
        len(classified) == 1
        and classification_margin is not None
        and classification_margin >= args.minimum_classification_margin
    )
    payload = {
        "schemaVersion": 1,
        "artifactType": "river_tile_observations",
        "roundId": args.round_id,
        "observations": observations,
        "summary": {
            "changeCount": len(changes),
            "classificationMargin": (
                round(classification_margin, 6)
                if classification_margin is not None
                else None
            ),
            "minimumClassificationMargin": args.minimum_classification_margin,
            "status": "inferred" if inferred else "needs_review",
        },
    }
    write_json_atomic(args.output, payload)
    print(f"wrote {len(observations)} river observations: {args.output}")
    return 0 if inferred else 3


def _cmd_observe_river_sequence(args: argparse.Namespace) -> int:
    paths = sorted(Path(args.frames_dir).glob(args.pattern))
    if len(paths) < 3:
        raise HaihuCreatorError("observe-river-sequence requires at least three frames")
    layout = RiverLayout(
        change_roi=tuple(args.roi),
        patch_padding=tuple(args.patch_padding),
        patch_padding_variants=tuple(tuple(value) for value in args.patch_padding_variant),
        exclusions=tuple(tuple(value) for value in args.exclude),
        reject_roi_border=args.reject_roi_border,
    )
    frames = [
        RiverFrame(
            frame_index=index,
            timestamp_seconds=args.start_seconds + index / args.fps,
            rgb=_read_rgb(path),
        )
        for index, path in enumerate(paths)
    ]
    sequences = scan_river_change_sequence(
        frames,
        layout,
        minimum_changed_pixels=args.minimum_changed_pixels,
        maximum_frame_gap=args.maximum_frame_gap,
    )
    classifier = _build_tile_classifier(args)
    observations = []
    margins = []
    for index, sequence in enumerate(sequences):
        classified = classify_river_tile_candidate(
            sequence.confirmation.rgb,
            sequence.candidate,
            layout,
            classifier,
            limit=args.tile_candidate_limit,
        )
        margin = (
            classified.predictions[1].score - classified.predictions[0].score
            if len(classified.predictions) >= 2
            else None
        )
        margins.append(margin)
        ref = (
            args.observation_ref
            if len(sequences) == 1
            else f"{args.observation_ref}-river-{index + 1:02d}"
        )
        before_path = paths[sequence.before.frame_index]
        after_path = paths[sequence.after.frame_index]
        confirmation_path = paths[sequence.confirmation.frame_index]
        observations.append(
            {
                "observationRef": ref,
                "discardCandidates": classified.discard_candidates(
                    temperature=args.score_temperature
                ),
                "sourceFrames": [
                    str(before_path),
                    str(after_path),
                    str(confirmation_path),
                ],
                "sourceSequencePositions": {
                    "before": sequence.before.frame_index,
                    "after": sequence.after.frame_index,
                    "confirmation": sequence.confirmation.frame_index,
                },
                "changeObservationCount": sequence.cluster.observation_count,
                "changeCandidate": classified.change.to_dict(),
                "patchBoxes": [list(box) for box in classified.patch_boxes],
                "predictions": [
                    {
                        "tile": prediction.code,
                        "score": round(prediction.score, 6),
                        "quarterTurns": prediction.quarter_turns,
                    }
                    for prediction in classified.predictions
                ],
            }
        )
    inferred = (
        len(observations) == 1
        and margins[0] is not None
        and margins[0] >= args.minimum_classification_margin
    )
    payload = {
        "schemaVersion": 1,
        "artifactType": "river_tile_observations",
        "roundId": args.round_id,
        "observations": observations,
        "summary": {
            "changeCount": len(observations),
            "classificationMargins": [
                round(value, 6) if value is not None else None for value in margins
            ],
            "minimumClassificationMargin": args.minimum_classification_margin,
            "status": "inferred" if inferred else "needs_review",
        },
    }
    write_json_atomic(args.output, payload)
    print(f"wrote {len(observations)} river observations: {args.output}")
    return 0 if inferred else 3


def _cmd_evaluate_confidence(args: argparse.Namespace) -> int:
    payload = build_confidence_evaluation(
        read_json(args.recognition),
        read_json(args.shots),
    )
    write_json_atomic(args.output, payload)
    print(f"evaluated {payload['sampleCount']} observations: {args.output}")
    return 0


def _cmd_evaluate_pipeline_stages(args: argparse.Namespace) -> int:
    def optional(path: str | None) -> dict | None:
        return read_json(path) if path else None

    payload = build_pipeline_stage_evaluation(
        recognition=optional(args.recognition),
        grouped_events=optional(args.grouped_events),
        automatic_discards=optional(args.automatic_discards),
        discard_actor_evaluation=optional(args.discard_actor_evaluation),
        discard_tile_evaluation=optional(args.discard_tile_evaluation),
        reconstructed=optional(args.reconstructed),
        ground_truth=optional(args.ground_truth),
    )
    write_json_atomic(args.output, payload)
    print(
        "pipeline stage evaluation: "
        f"first problem={payload['firstUnresolvedOrFailedStage']}: {args.output}"
    )
    return 0


def _cmd_group_events(args: argparse.Namespace) -> int:
    artifacts = [read_json(path) for path in args.recognition]
    observations = []
    seen = set()
    for artifact in artifacts:
        for value in artifact.get("observations", []):
            ref = str(value["observationRef"])
            if ref in seen:
                raise ValueError(f"duplicate recognition observation {ref}")
            seen.add(ref)
            observations.append(value)
    recognition = {
        "roundId": artifacts[0].get("roundId") if artifacts else None,
        "observations": observations,
    }
    payload = group_hand_events(
        read_json(args.shots),
        recognition,
        maximum_time_gap_seconds=args.maximum_time_gap_seconds,
        minimum_hand_box_iou=args.minimum_hand_box_iou,
        start_seconds=args.start_seconds,
        end_seconds=args.end_seconds,
    )
    write_json_atomic(args.output, payload)
    print(
        f"grouped {payload['summary']['inputObservationCount']} observations into "
        f"{payload['summary']['eventCount']} events: {args.output}"
    )
    return 0


def _cmd_cluster_nameplates(args: argparse.Namespace) -> int:
    payload = cluster_event_nameplates(
        read_json(args.events), class_count=args.class_count
    )
    write_json_atomic(args.output, payload)
    print(f"clustered {len(payload['events'])} events: {args.output}")
    return 0


def _cmd_classify_nameplates(args: argparse.Namespace) -> int:
    payload = classify_event_nameplates_from_prototypes(
        read_json(args.events),
        prototype_classes=read_json(args.prototype_classes),
        prototype_events=read_json(args.prototype_events),
    )
    write_json_atomic(args.output, payload)
    print(f"classified {len(payload['events'])} events: {args.output}")
    return 0


def _cmd_track_visible_counts(args: argparse.Namespace) -> int:
    class_to_player: dict[str, int] = {}
    for value in args.class_player:
        plate_class, separator, player = value.partition("=")
        if not separator:
            raise ValueError("--class-player must be PLATE_CLASS=PLAYER")
        class_to_player[plate_class] = int(player)
    payload = track_visible_counts(
        events_artifact=read_json(args.events),
        class_artifact=read_json(args.classes),
        recognition_artifacts=[read_json(path) for path in args.recognition],
        class_to_player=class_to_player,
    )
    write_json_atomic(args.output, payload)
    print(
        f"tracked {sum(len(value['events']) for value in payload['players'])} "
        f"events and {len(payload['observedCountChanges'])} observed count changes: "
        f"{args.output}"
    )
    return 0


def _cmd_assemble(args: argparse.Namespace) -> int:
    spec = read_json(args.spec)
    recognitions = [read_json(path) for path in args.recognition]
    if args.river_evidence:
        river_artifacts = [read_json(path) for path in args.river_evidence]
        by_round = {str(value["roundId"]): index for index, value in enumerate(recognitions)}
        for artifact in river_artifacts:
            round_id = str(artifact["roundId"])
            if round_id not in by_round:
                raise ValueError(f"river evidence references unknown round {round_id}")
            index = by_round[round_id]
            recognitions[index] = attach_river_evidence(
                recognitions[index], artifact.get("observations", [])
            )
    manifest, reviews = assemble_game_manifest(spec, recognitions)
    write_json_atomic(args.output, manifest)
    review_output = (
        Path(args.review_output)
        if args.review_output
        else Path(args.output).with_name("assembly_review_queue.json")
    )
    write_json_atomic(review_output, reviews)
    review_count = len(reviews["items"])
    print(
        f"assembled {manifest['summary']['assembledRoundCount']} of "
        f"{manifest['summary']['requestedRoundCount']} rounds "
        f"with {review_count} reviews: {args.output}"
    )
    return 3 if review_count else 0


def _cmd_validate(args: argparse.Namespace) -> int:
    reconstructed = read_json(args.input)
    validation = validate_reconstructed(reconstructed)
    write_json_atomic(args.output, validation)
    errors = validation["summary"]["errorCount"]
    warnings = validation["summary"]["warningCount"]
    print(f"validation errors={errors} warnings={warnings}: {args.output}")
    return 0 if validation["valid"] else 3


def _cmd_build_turn_timeline(args: argparse.Namespace) -> int:
    river = read_json(args.river_states)
    calls = [read_json(path) for path in args.call_evidence]
    timeline = build_turn_timeline(
        river,
        calls,
        dealer=args.dealer,
        match_tolerance_seconds=args.match_tolerance_seconds,
    )
    write_json_atomic(args.output, timeline)
    summary = timeline["summary"]
    print(
        f"wrote {summary['turnCount']} turns / "
        f"{summary['discardCount']} discards / "
        f"{summary['callCount']} calls: {args.output}"
    )
    return 0


def _cmd_compare_turn_timeline(args: argparse.Namespace) -> int:
    timeline = read_json(args.timeline)
    reference = read_json(args.reference)
    report = compare_turn_timeline_with_reference(timeline, reference)
    write_json_atomic(args.output, report)
    comparison = report["comparison"]
    print(
        f"turn structure "
        f"{comparison['chronologicalActorStartEndExactCount']}/"
        f"{comparison['chronologicalActorStartEndTotal']}: {args.output}"
    )
    return 0 if report["status"] == "exact_structure_match" else 3


def _cmd_attach_turn_observations(args: argparse.Namespace) -> int:
    timeline = read_json(args.timeline)
    observations = [read_json(path) for path in args.observation]
    bindings = read_json(args.bindings)
    result = attach_turn_observations(timeline, observations, bindings)
    write_json_atomic(args.output, result)
    summary = result["summary"]
    print(
        f"attached candidates to {summary['tileCandidateRoleCount']} turn roles; "
        f"confirmed={summary['confirmedTileRoleCount']}: {args.output}"
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    spec = read_json(args.spec)
    reconstructed = read_json(args.reconstructed)
    validation = read_json(args.validation)
    raw_path, evidence_path = export_reconstructed_game(
        spec=spec,
        reconstructed=reconstructed,
        validation=validation,
        output_dir=args.output_dir,
    )
    print(f"wrote compatible raw: {raw_path}")
    print(f"wrote evidence: {evidence_path}")
    return 0


def _cmd_fact_check(args: argparse.Namespace) -> int:
    report, reviews = build_fact_check(
        reconstructed_path=args.reconstructed,
        candidate_path=args.candidate,
        reference_path=args.reference,
    )
    write_json_atomic(args.output, report)
    review_output = (
        Path(args.review_output)
        if args.review_output
        else Path(args.output).with_name("fact_check_review_queue.json")
    )
    write_json_atomic(review_output, reviews)
    major = report["summary"]["majorCount"]
    minor = report["summary"]["minorCount"]
    print(f"fact-check major={major} minor={minor}: {args.output}")
    if bool(args.evidence) != bool(args.final_output_dir):
        raise ValueError("--evidence and --final-output-dir must be specified together")
    if args.final_output_dir and not major:
        raw_path, evidence_path = finalize_fact_checked_candidate(
            report=report,
            candidate_path=args.candidate,
            evidence_path=args.evidence,
            output_dir=args.final_output_dir,
        )
        print(f"promoted final raw: {raw_path}")
        print(f"promoted final evidence: {evidence_path}")
    return 4 if major else 0


def _cmd_run(args: argparse.Namespace) -> int:
    outcome = run_manifest_pipeline(
        video_path=args.video,
        manifest_path=args.manifest,
        spec_path=args.spec,
        participants_path=args.participants,
        work_dir=args.work_dir,
        reference_path=args.reference,
        beam_config=BeamSearchConfig(
            beam_width=args.beam_width,
            maximum_expanded_hypotheses_per_observation=args.maximum_expanded,
            maximum_reconstruction_seconds_per_round=args.maximum_round_seconds,
        ),
    )
    reused = ",".join(outcome.reused_stages) or "none"
    print(f"run stopped at {outcome.stage}; reused={reused}: {outcome.work_dir}")
    return outcome.exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mleague-haihu")
    subparsers = parser.add_subparsers(dest="command", required=True)

    schedule_parser = subparsers.add_parser("schedule", help="official schedule tools")
    schedule_sub = schedule_parser.add_subparsers(dest="schedule_command", required=True)
    fetch = schedule_sub.add_parser("fetch", help="fetch and validate official schedule")
    fetch.add_argument("--season", default="2025-26")
    fetch.add_argument("--month", required=True, type=_year_month)
    fetch.add_argument("--output", required=True)
    fetch.add_argument("--timeout", type=float, default=20.0)
    fetch.set_defaults(func=_cmd_schedule_fetch)

    probe = subparsers.add_parser("probe", help="probe a local video")
    probe.add_argument("video")
    probe.add_argument("--output")
    probe.add_argument("--skip-hash", action="store_true")
    probe.set_defaults(func=_cmd_probe)

    snapshot = subparsers.add_parser(
        "snapshot-run", help="extract snapshots and create a snapshot ledger"
    )
    snapshot.add_argument("video")
    snapshot.add_argument("--output-root", required=True)
    snapshot.add_argument("--start-seconds", type=float, default=0.0)
    snapshot.add_argument("--end-seconds", type=float)
    snapshot.add_argument("--fps", type=float, default=8.0)
    snapshot.add_argument("--width", type=int, default=960)
    snapshot.add_argument("--round-id", default="")
    snapshot.add_argument("--force", action="store_true")
    snapshot.set_defaults(func=_cmd_snapshot_run)

    snapshot_validate = subparsers.add_parser(
        "snapshot-validate", help="validate a snapshot ledger and its image paths"
    )
    snapshot_validate.add_argument("ledger")
    snapshot_validate.set_defaults(func=_cmd_snapshot_validate)

    assign_round = subparsers.add_parser(
        "assign-round", help="atomically assign observed round information to a snapshot ledger"
    )
    assign_round.add_argument("ledger")
    assign_round.add_argument("observations")
    assign_round.add_argument("--audit", required=True)
    assign_round.set_defaults(func=_cmd_assign_round)

    assign_from_scenes = subparsers.add_parser(
        "assign-round-from-scenes",
        help="use existing scene-scan OCR/cluster output to update the snapshot ledger",
    )
    assign_from_scenes.add_argument("ledger")
    assign_from_scenes.add_argument("scenes")
    assign_from_scenes.add_argument("--audit", required=True)
    assign_from_scenes.add_argument("--time-offset", type=float, default=0.0)
    assign_from_scenes.add_argument("--end-time", type=float)
    assign_from_scenes.set_defaults(func=_cmd_assign_round_from_scenes)

    scan = subparsers.add_parser("scan", help="extract keyframes and build scene index")
    scan.add_argument("video")
    scan.add_argument("--output-dir", required=True)
    scan.add_argument("--width", type=int, default=960)
    scan.add_argument(
        "--season",
        help="use the versioned broadcast profile to validate round overlays",
    )
    scan.add_argument("--force", action="store_true")
    scan.set_defaults(func=_cmd_scan)

    action_scan = subparsers.add_parser(
        "scan-action-interval",
        help="extract a fixed-fps round interval and index camera shots/classes",
    )
    action_scan.add_argument("video")
    action_scan.add_argument("--round-id", required=True)
    action_scan.add_argument("--start-seconds", type=float, required=True)
    action_scan.add_argument("--end-seconds", type=float, required=True)
    action_scan.add_argument("--fps", type=float, required=True)
    action_scan.add_argument("--output-dir", required=True)
    action_scan.add_argument("--width", type=int, default=960)
    action_scan.add_argument("--cut-threshold", type=float, default=0.12)
    action_scan.add_argument("--camera-class-threshold", type=float, default=0.10)
    action_scan.add_argument(
        "--season",
        help=(
            "use the versioned broadcast vision profile for automatic "
            "identity-camera separation"
        ),
    )
    action_scan.add_argument(
        "--identity-cut-roi",
        nargs=4,
        type=float,
        metavar=("L", "T", "R", "B"),
        help="stable physical nameplate ROI used to split aligned player cameras",
    )
    action_scan.add_argument(
        "--identity-cut-threshold", type=float, default=0.08
    )
    action_scan.add_argument("--force", action="store_true")
    action_scan.set_defaults(func=_cmd_scan_action_interval)

    participants = subparsers.add_parser(
        "extract-opening-participants",
        help=(
            "resolve the four East-1 seats from the persistent lower player "
            "panels before any actor/discard processing"
        ),
    )
    participants.add_argument("--input", required=True)
    participants.add_argument("--season", required=True)
    participants.add_argument("--output", required=True)
    participants.add_argument("--evidence-dir", required=True)
    participants.add_argument(
        "--team",
        action="append",
        help=(
            "candidate team shown in the match; repeat four times. If omitted, "
            "all canonical teams are considered"
        ),
    )
    participants.add_argument("--maximum-frames", type=int, default=5)
    participants.add_argument(
        "--minimum-frame-gap-seconds",
        type=float,
        default=0.50,
    )
    participants.set_defaults(func=_cmd_extract_opening_participants)

    carried_participants = subparsers.add_parser(
        "carry-forward-participants",
        help=(
            "carry fixed match identities from a resolved prior round and "
            "refresh points from an automatic current-round panel artifact"
        ),
    )
    carried_participants.add_argument("--previous", required=True)
    carried_participants.add_argument("--current", required=True)
    carried_participants.add_argument("--output", required=True)
    carried_participants.set_defaults(func=_cmd_carry_forward_participants)

    automatic_discards = subparsers.add_parser(
        "detect-automatic-discards",
        help=(
            "select stable table cameras and detect discards without reviewed "
            "camera-class labels"
        ),
    )
    automatic_discards.add_argument("--input", required=True)
    automatic_discards.add_argument("--participants", required=True)
    automatic_discards.add_argument(
        "--next-round-participants",
        help=(
            "optional automatic opening_participants artifact for the next "
            "round; enables score-transition terminal tsumo filtering"
        ),
    )
    automatic_discards.add_argument("--identity-evidence-dir", required=True)
    automatic_discards.add_argument("--season", required=True)
    automatic_discards.add_argument("--minimum-changed-pixels", type=int, default=80)
    automatic_discards.add_argument("--maximum-frame-gap", type=int, default=4)
    automatic_discards.add_argument("--motion-threshold", type=float, default=0.025)
    automatic_discards.add_argument("--output", required=True)
    automatic_discards.set_defaults(func=_cmd_detect_automatic_discards)

    automatic_discard_motions = subparsers.add_parser(
        "detect-automatic-discard-motions",
        help=(
            "detect physical discard motions without participant or actor "
            "resolution"
        ),
    )
    automatic_discard_motions.add_argument("--input", required=True)
    automatic_discard_motions.add_argument("--season", required=True)
    automatic_discard_motions.add_argument(
        "--minimum-changed-pixels", type=int, default=80
    )
    automatic_discard_motions.add_argument(
        "--maximum-frame-gap", type=int, default=4
    )
    automatic_discard_motions.add_argument(
        "--motion-threshold", type=float, default=0.025
    )
    automatic_discard_motions.add_argument("--output", required=True)
    automatic_discard_motions.set_defaults(
        func=_cmd_detect_automatic_discard_motions
    )

    motion_comparison = subparsers.add_parser(
        "compare-discard-motion-timestamps",
        help=(
            "diagnostically compare automatic motion times with a reviewed "
            "timeline; never usable for goal decisions"
        ),
    )
    motion_comparison.add_argument("--input", required=True)
    motion_comparison.add_argument("--reference", required=True)
    motion_comparison.add_argument("--maximum-delta-seconds", type=float, default=2.0)
    motion_comparison.add_argument("--output", required=True)
    motion_comparison.set_defaults(func=_cmd_compare_discard_motion_timestamps)

    call_brackets = subparsers.add_parser(
        "bracket-calls",
        help="bracket automatic meld transitions with adjacent discard motions",
    )
    call_brackets.add_argument("--discards", required=True)
    call_brackets.add_argument("--meld-insets", required=True)
    call_brackets.add_argument("--output", required=True)
    call_brackets.set_defaults(func=_cmd_bracket_calls)

    call_outcomes = subparsers.add_parser(
        "attach-call-outcomes",
        help="annotate discard persistence or removal using automatic call brackets",
    )
    call_outcomes.add_argument("--discards", required=True)
    call_outcomes.add_argument("--call-brackets", required=True)
    call_outcomes.add_argument("--output", required=True)
    call_outcomes.set_defaults(func=_cmd_attach_call_outcomes)

    later_river = subparsers.add_parser(
        "find-later-river-changes",
        help="find candidate river persistence in the next same-camera shot",
    )
    later_river.add_argument("--discards", required=True)
    later_river.add_argument("--action-index", required=True)
    later_river.add_argument("--season", required=True)
    later_river.add_argument("--minimum-changed-pixels", type=int, default=80)
    later_river.add_argument("--maximum-revisit-seconds", type=float, default=30.0)
    later_river.add_argument("--minimum-registration-score", type=float, default=0.75)
    later_river.add_argument("--output", required=True)
    later_river.set_defaults(func=_cmd_find_later_river_changes)

    river_slots = subparsers.add_parser(
        "track-river-slot-occupancy",
        help="track unresolved discards through independent river-slot occupancy",
    )
    river_slots.add_argument("--discards", required=True)
    river_slots.add_argument("--action-index", required=True)
    river_slots.add_argument("--season", required=True)
    river_slots.add_argument("--output", required=True)
    river_slots.set_defaults(func=_cmd_track_river_slot_occupancy)

    draw_motions = subparsers.add_parser(
        "detect-draw-motions",
        help="detect image-observed draw motion inside automatically derived turn windows",
    )
    draw_motions.add_argument("--action-index", required=True)
    draw_motions.add_argument("--discards", required=True)
    draw_motions.add_argument("--call-brackets", required=True)
    draw_motions.add_argument(
        "--terminal-kind",
        required=True,
        choices=("ron", "tsumo", "exhaustive_draw", "unknown"),
    )
    draw_motions.add_argument("--motion-threshold", type=float, default=0.035)
    draw_motions.add_argument("--output", required=True)
    draw_motions.set_defaults(func=_cmd_detect_draw_motions)

    refine_draw_motions = subparsers.add_parser(
        "refine-draw-motions",
        help="fine-scan only draw windows missed by the coarse detector",
    )
    refine_draw_motions.add_argument("--video", required=True)
    refine_draw_motions.add_argument("--input", required=True)
    refine_draw_motions.add_argument("--output-dir", required=True)
    refine_draw_motions.add_argument("--fps", type=float, default=30.0)
    refine_draw_motions.add_argument("--width", type=int, default=640)
    refine_draw_motions.add_argument("--motion-threshold", type=float, default=0.035)
    refine_draw_motions.add_argument("--cut-threshold", type=float, default=0.20)
    refine_draw_motions.add_argument("--force", action="store_true")
    refine_draw_motions.add_argument("--output", required=True)
    refine_draw_motions.set_defaults(func=_cmd_refine_draw_motions)

    pickup_evidence = subparsers.add_parser(
        "classify-draw-pickup-evidence",
        help="measure wall contact and handward transport for draw candidates",
    )
    pickup_evidence.add_argument("--coarse", required=True)
    pickup_evidence.add_argument("--refined", required=True)
    pickup_evidence.add_argument("--coarse-image-root", required=True)
    pickup_evidence.add_argument("--refined-image-root", default=".")
    pickup_evidence.add_argument("--output", required=True)
    pickup_evidence.set_defaults(func=_cmd_classify_draw_pickup_evidence)

    nameplate_candidates = subparsers.add_parser(
        "export-nameplate-training-candidates",
        help=(
            "copy time-spaced match-local plate images into anonymous review "
            "groups; accepted training folders remain empty"
        ),
    )
    nameplate_candidates.add_argument("--input", required=True)
    nameplate_candidates.add_argument("--output-root", required=True)
    nameplate_candidates.add_argument("--match-id", required=True)
    nameplate_candidates.add_argument("--source-root", default=".")
    nameplate_candidates.add_argument(
        "--minimum-time-gap-seconds", type=float, default=5.0
    )
    nameplate_candidates.add_argument(
        "--maximum-per-plate", type=int, default=120
    )
    nameplate_candidates.set_defaults(
        func=_cmd_export_nameplate_training_candidates
    )

    nameplate_model = subparsers.add_parser(
        "train-nameplate-pair-model",
        help=(
            "train a universal same/different plate classifier from reviewed "
            "match-local accepted groups"
        ),
    )
    nameplate_model.add_argument("--root", required=True)
    nameplate_model.add_argument("--output", required=True)
    nameplate_model.add_argument(
        "--maximum-pairs-per-label-per-match", type=int, default=2000
    )
    nameplate_model.set_defaults(func=_cmd_train_nameplate_pair_model)

    automatic_discard_comparison = subparsers.add_parser(
        "compare-automatic-discards",
        help="post-freeze comparison of automatic discard actors with raw",
    )
    automatic_discard_comparison.add_argument("--input", required=True)
    automatic_discard_comparison.add_argument("--raw", required=True)
    automatic_discard_comparison.add_argument("--reference-round-id")
    automatic_discard_comparison.add_argument("--output", required=True)
    automatic_discard_comparison.set_defaults(
        func=_cmd_compare_automatic_discards
    )

    automatic_calls = subparsers.add_parser(
        "align-automatic-calls",
        help="attach persistent meld states to their caller discard turns",
    )
    automatic_calls.add_argument("--discards", required=True)
    automatic_calls.add_argument("--melds", required=True)
    automatic_calls.add_argument("--season", required=True)
    automatic_calls.add_argument("--output", required=True)
    automatic_calls.set_defaults(func=_cmd_align_automatic_calls)

    automatic_tiles = subparsers.add_parser(
        "classify-automatic-discard-tiles",
        help="classify frozen river candidates using only generic tile templates",
    )
    automatic_tiles.add_argument("--input", required=True)
    automatic_tiles.add_argument("--template-dir", required=True)
    automatic_tiles.add_argument("--limit", type=int, default=10)
    automatic_tiles.add_argument("--output", required=True)
    automatic_tiles.set_defaults(func=_cmd_classify_automatic_discard_tiles)

    automatic_tile_comparison = subparsers.add_parser(
        "compare-automatic-discard-tiles",
        help="post-freeze comparison of automatic discard tile predictions with raw",
    )
    automatic_tile_comparison.add_argument("--input", required=True)
    automatic_tile_comparison.add_argument("--raw", required=True)
    automatic_tile_comparison.add_argument("--reference-round-id")
    automatic_tile_comparison.add_argument("--output", required=True)
    automatic_tile_comparison.set_defaults(
        func=_cmd_compare_automatic_discard_tiles
    )

    diagnostic_tile_classifiers = subparsers.add_parser(
        "classify-discard-tile-classifiers-diagnostic",
        help="compare template and frozen HOG/colour SVM on identical river patches",
    )
    diagnostic_tile_classifiers.add_argument("--input", required=True)
    diagnostic_tile_classifiers.add_argument("--template-dir", required=True)
    diagnostic_tile_classifiers.add_argument("--model", required=True)
    diagnostic_tile_classifiers.add_argument("--limit", type=int, default=10)
    diagnostic_tile_classifiers.add_argument("--output", required=True)
    diagnostic_tile_classifiers.set_defaults(
        func=_cmd_classify_discard_tile_classifiers_diagnostic
    )

    diagnostic_tile_comparison = subparsers.add_parser(
        "compare-discard-tile-classifiers-diagnostic",
        help="post-freeze raw comparison for the diagnostic classifier experiment",
    )
    diagnostic_tile_comparison.add_argument("--input", required=True)
    diagnostic_tile_comparison.add_argument("--raw", required=True)
    diagnostic_tile_comparison.add_argument("--reference-round-id")
    diagnostic_tile_comparison.add_argument("--output", required=True)
    diagnostic_tile_comparison.set_defaults(
        func=_cmd_compare_discard_tile_classifiers_diagnostic
    )

    training_candidates = subparsers.add_parser(
        "extract-tile-training-candidates",
        help="extract unlabelled individual hand-tile images for human curation",
    )
    training_candidates.add_argument("video")
    training_candidates.add_argument("--output-dir", required=True)
    training_candidates.add_argument("--fps", type=float, default=1.0)
    training_candidates.add_argument("--width", type=int, default=960)
    training_candidates.add_argument("--minimum-hand-score", type=float, default=100.0)
    training_candidates.add_argument(
        "--minimum-geometry-score", type=float, default=50.0
    )
    training_candidates.add_argument(
        "--maximum-count-residual", type=float, default=0.90
    )
    training_candidates.add_argument(
        "--minimum-patch-sharpness", type=float, default=20.0
    )
    training_candidates.add_argument(
        "--minimum-patch-light-fraction", type=float, default=0.22
    )
    training_candidates.add_argument("--workers", type=int, default=4)
    training_candidates.add_argument("--start-seconds", type=float, default=0.0)
    training_candidates.add_argument("--append", action="store_true")
    training_candidates.set_defaults(func=_cmd_extract_tile_training_candidates)

    single_tile_candidates = subparsers.add_parser(
        "filter-single-tile-training-candidates",
        help="retain only fragments with one dominant physical tile",
    )
    single_tile_candidates.add_argument("--input-dir", required=True)
    single_tile_candidates.add_argument("--output-dir", required=True)
    single_tile_candidates.add_argument(
        "--minimum-timestamp-seconds", type=float, default=0.0
    )
    single_tile_candidates.add_argument(
        "--lateral-crop-fraction", type=float, default=0.08
    )
    single_tile_candidates.set_defaults(
        func=_cmd_filter_single_tile_training_candidates
    )

    diverse_training_candidates = subparsers.add_parser(
        "extract-diverse-tile-training-candidates",
        help="uniformly sample multiple videos and remove near-duplicate tiles",
    )
    diverse_training_candidates.add_argument("video_dir")
    diverse_training_candidates.add_argument(
        "--include-name",
        action="append",
        help="include only this exact filename; repeat for multiple videos",
    )
    diverse_training_candidates.add_argument(
        "--batch-count",
        type=int,
        choices=range(1, 33),
        help="split the sorted video list into this many modulo batches",
    )
    diverse_training_candidates.add_argument(
        "--batch-index",
        type=int,
        default=0,
        help="zero-based modulo batch to process with --batch-count",
    )
    diverse_training_candidates.add_argument("--output-dir", required=True)
    diverse_training_candidates.add_argument(
        "--interval-seconds", type=float, default=30.0
    )
    diverse_training_candidates.add_argument("--width", type=int, default=960)
    diverse_training_candidates.add_argument(
        "--duplicate-window-seconds", type=float, default=120.0
    )
    diverse_training_candidates.add_argument(
        "--maximum-hash-distance", type=int, default=4
    )
    diverse_training_candidates.add_argument(
        "--maximum-per-timestamp", type=int, default=6
    )
    diverse_training_candidates.add_argument(
        "--segment-start-seconds", type=float, default=0.0
    )
    diverse_training_candidates.add_argument(
        "--segment-end-seconds", type=float
    )
    diverse_training_candidates.add_argument(
        "--candidate-selection-mode",
        choices=("broad", "standard", "face_filter_recovery"),
        default="broad",
    )
    diverse_training_candidates.set_defaults(
        func=_cmd_extract_diverse_tile_training_candidates
    )

    merge_training_candidates = subparsers.add_parser(
        "merge-diverse-tile-training-candidates",
        help="merge completed diverse-candidate extraction batches",
    )
    merge_training_candidates.add_argument("source_dirs", nargs="+")
    merge_training_candidates.add_argument("--output-dir", required=True)
    merge_training_candidates.set_defaults(
        func=_cmd_merge_diverse_tile_training_candidates
    )

    segment_wave = subparsers.add_parser(
        "extract-diverse-tile-segment-wave",
        help="run the next resumable wave of bounded video segments",
    )
    segment_wave.add_argument("video_dir")
    segment_wave.add_argument("--staging-dir", required=True)
    segment_wave.add_argument(
        "--catalog-csv",
        help="process only train-split video_filename rows from this catalog",
    )
    segment_wave.add_argument(
        "--run-until-complete",
        action="store_true",
        help="continue running waves until every segment is complete",
    )
    segment_wave.add_argument("--segment-seconds", type=float, default=600.0)
    segment_wave.add_argument("--workers", type=int, default=2)
    segment_wave.add_argument("--interval-seconds", type=float, default=5.0)
    segment_wave.add_argument("--width", type=int, default=960)
    segment_wave.add_argument(
        "--duplicate-window-seconds", type=float, default=60.0
    )
    segment_wave.add_argument("--maximum-hash-distance", type=int, default=4)
    segment_wave.add_argument(
        "--maximum-per-timestamp", type=int, default=8
    )
    segment_wave.set_defaults(func=_cmd_extract_diverse_tile_segment_wave)

    discard_actions = subparsers.add_parser(
        "detect-discard-actions",
        help="detect before/action/after discard placement candidates by camera class",
    )
    discard_actions.add_argument("--input", required=True, help="action_scan.json")
    discard_actions.add_argument("--camera-class", type=int, required=True)
    discard_actions.add_argument(
        "--roi", nargs=4, required=True, type=float, metavar=("L", "T", "R", "B")
    )
    discard_actions.add_argument(
        "--exclude",
        nargs=4,
        action="append",
        default=[],
        type=float,
        metavar=("L", "T", "R", "B"),
    )
    discard_actions.add_argument("--reject-roi-border", action="store_true")
    discard_actions.add_argument("--minimum-changed-pixels", type=int, default=80)
    discard_actions.add_argument("--maximum-frame-gap", type=int, default=4)
    discard_actions.add_argument("--motion-threshold", type=float, default=0.025)
    discard_actions.add_argument(
        "--all-motion-episodes",
        action="store_true",
        help="emit every complete river-ROI motion episode instead of one per shot",
    )
    discard_actions.add_argument(
        "--persistent-tile-only",
        action="store_true",
        help="drop motion-only candidates (unsafe when a discard is called)",
    )
    discard_actions.add_argument("--output", required=True)
    discard_actions.set_defaults(func=_cmd_detect_discard_actions)

    refine_discard_actions = subparsers.add_parser(
        "refine-discard-actions",
        help="fine-scan incomplete discard candidates at higher fps",
    )
    refine_discard_actions.add_argument("video")
    refine_discard_actions.add_argument("--input", required=True)
    refine_discard_actions.add_argument("--output-dir", required=True)
    refine_discard_actions.add_argument("--output", required=True)
    refine_discard_actions.add_argument(
        "--camera-class", type=int, action="append", default=[]
    )
    refine_discard_actions.add_argument(
        "--roi", nargs=4, required=True, type=float, metavar=("L", "T", "R", "B")
    )
    refine_discard_actions.add_argument("--fps", type=float, default=30.0)
    refine_discard_actions.add_argument("--width", type=int, default=640)
    refine_discard_actions.add_argument("--padding-seconds", type=float, default=0.75)
    refine_discard_actions.add_argument("--cut-threshold", type=float, default=0.20)
    refine_discard_actions.add_argument("--motion-threshold", type=float, default=0.004)
    refine_discard_actions.add_argument("--maximum-quiet-gap", type=int, default=15)
    refine_discard_actions.add_argument(
        "--minimum-changed-pixels", type=int, default=80
    )
    refine_discard_actions.add_argument("--force", action="store_true")
    refine_discard_actions.set_defaults(func=_cmd_refine_discard_actions)

    observe = subparsers.add_parser(
        "observe-round", help="index stable hand shots in an extracted round"
    )
    observe.add_argument("--frames-dir", required=True)
    observe.add_argument("--pattern", default="frame_*.jpg")
    observe.add_argument("--start-seconds", required=True, type=float)
    observe.add_argument("--fps", required=True, type=float)
    observe.add_argument("--output", required=True)
    observe.add_argument("--minimum-hand-score", type=float, default=120.0)
    observe.add_argument("--maximum-frame-gap", type=int, default=2)
    observe.add_argument("--cut-threshold", type=float, default=0.12)
    observe.add_argument("--hand-change-threshold", type=float, default=0.14)
    observe.set_defaults(func=_cmd_observe_round)

    dora = subparsers.add_parser(
        "detect-dora-increases",
        help="find sustained new dora-indicator slots in the 2025-26 overlay",
    )
    dora.add_argument("--frames-dir", required=True)
    dora.add_argument("--pattern", default="frame_*.jpg")
    dora.add_argument("--start-seconds", type=float, default=0.0)
    dora.add_argument("--fps", type=float, required=True)
    dora.add_argument("--initial-count", type=int, default=1)
    dora.add_argument("--output", required=True)
    dora.set_defaults(func=_cmd_detect_dora_increases)

    meld_insets = subparsers.add_parser(
        "detect-meld-insets",
        help="find red-bordered lower-right meld insets in the 2025-26 overlay",
    )
    meld_insets.add_argument("--frames-dir", required=True)
    meld_insets.add_argument("--pattern", default="frame_*.jpg")
    meld_insets.add_argument("--start-seconds", type=float, default=0.0)
    meld_insets.add_argument("--fps", type=float, required=True)
    meld_insets.add_argument("--output", required=True)
    meld_insets.set_defaults(func=_cmd_detect_meld_insets)

    meld_inventory = subparsers.add_parser(
        "build-meld-inventory",
        help="stabilize whole-round meld snapshots and create fine-scan windows",
    )
    meld_inventory.add_argument("--observations", required=True)
    meld_inventory.add_argument("--minimum-stable-observations", type=int, default=2)
    meld_inventory.add_argument("--fine-scan-padding-seconds", type=float, default=3.0)
    meld_inventory.add_argument("--output", required=True)
    meld_inventory.set_defaults(func=_cmd_build_meld_inventory)

    meld_contents = subparsers.add_parser(
        "extract-meld-contents",
        help="rectify one representative image per persistent meld content state",
    )
    meld_contents.add_argument("--insets", required=True)
    meld_contents.add_argument("--output-dir", required=True)
    meld_contents.add_argument("--output", required=True)
    meld_contents.set_defaults(func=_cmd_extract_meld_contents)

    kan_windows = subparsers.add_parser(
        "build-kan-windows",
        help="combine added-dora triggers and meld insets into fine-scan windows",
    )
    kan_windows.add_argument("--dora", required=True)
    kan_windows.add_argument("--meld-insets", required=True)
    kan_windows.add_argument("--lookback-seconds", type=float, default=20.0)
    kan_windows.add_argument("--followup-seconds", type=float, default=5.0)
    kan_windows.add_argument("--output", required=True)
    kan_windows.set_defaults(func=_cmd_build_kan_windows)

    river = subparsers.add_parser(
        "observe-river", help="detect and classify a persistent river-tile change"
    )
    river.add_argument("--before", required=True)
    river.add_argument("--after", required=True)
    river.add_argument("--confirmation", required=True)
    river.add_argument("--round-id", required=True)
    river.add_argument("--observation-ref", required=True)
    river.add_argument(
        "--roi", nargs=4, required=True, type=float, metavar=("L", "T", "R", "B")
    )
    river.add_argument(
        "--patch-padding",
        nargs=4,
        required=True,
        type=float,
        metavar=("L", "T", "R", "B"),
    )
    river.add_argument(
        "--patch-padding-variant",
        nargs=4,
        action="append",
        default=[],
        type=float,
        metavar=("L", "T", "R", "B"),
    )
    river.add_argument(
        "--exclude",
        nargs=4,
        action="append",
        default=[],
        type=float,
        metavar=("L", "T", "R", "B"),
    )
    river.add_argument("--reject-roi-border", action="store_true")
    river.add_argument("--minimum-changed-pixels", type=int, default=80)
    river.add_argument("--templates")
    river.add_argument("--calibration-dir")
    river.add_argument(
        "--classifier",
        choices=(
            "normalized-glyph",
            "glyph",
            "template",
            "embedding",
            "exemplar-embedding",
            "exemplar-pixel",
            "hog-colour-svm",
        ),
        default="normalized-glyph",
    )
    river.add_argument("--model")
    river.add_argument(
        "--require-model-provenance",
        action="store_true",
        help="deprecated; production model provenance is always required",
    )
    river.add_argument("--tile-candidate-limit", type=int, default=10)
    river.add_argument("--score-temperature", type=float, default=0.10)
    river.add_argument("--minimum-classification-margin", type=float, default=0.08)
    river.add_argument("--output", required=True)
    river.set_defaults(func=_cmd_observe_river)

    river_sequence = subparsers.add_parser(
        "observe-river-sequence",
        help="select and classify river changes inside one stable camera shot",
    )
    river_sequence.add_argument("--frames-dir", required=True)
    river_sequence.add_argument("--pattern", default="frame_*.jpg")
    river_sequence.add_argument("--round-id", required=True)
    river_sequence.add_argument("--observation-ref", required=True)
    river_sequence.add_argument("--start-seconds", type=float, default=0.0)
    river_sequence.add_argument("--fps", type=float, default=2.0)
    river_sequence.add_argument(
        "--roi", nargs=4, required=True, type=float, metavar=("L", "T", "R", "B")
    )
    river_sequence.add_argument(
        "--patch-padding",
        nargs=4,
        required=True,
        type=float,
        metavar=("L", "T", "R", "B"),
    )
    river_sequence.add_argument(
        "--patch-padding-variant",
        nargs=4,
        action="append",
        default=[],
        type=float,
        metavar=("L", "T", "R", "B"),
    )
    river_sequence.add_argument(
        "--exclude",
        nargs=4,
        action="append",
        default=[],
        type=float,
        metavar=("L", "T", "R", "B"),
    )
    river_sequence.add_argument("--reject-roi-border", action="store_true")
    river_sequence.add_argument("--minimum-changed-pixels", type=int, default=80)
    river_sequence.add_argument("--maximum-frame-gap", type=int, default=4)
    river_sequence.add_argument("--templates")
    river_sequence.add_argument("--calibration-dir")
    river_sequence.add_argument(
        "--classifier",
        choices=(
            "normalized-glyph",
            "glyph",
            "template",
            "embedding",
            "exemplar-embedding",
            "exemplar-pixel",
            "hog-colour-svm",
        ),
        default="normalized-glyph",
    )
    river_sequence.add_argument("--model")
    river_sequence.add_argument(
        "--require-model-provenance",
        action="store_true",
        help="deprecated; production model provenance is always required",
    )
    river_sequence.add_argument("--tile-candidate-limit", type=int, default=10)
    river_sequence.add_argument("--score-temperature", type=float, default=0.10)
    river_sequence.add_argument(
        "--minimum-classification-margin", type=float, default=0.08
    )
    river_sequence.add_argument("--output", required=True)
    river_sequence.set_defaults(func=_cmd_observe_river_sequence)

    confidence = subparsers.add_parser(
        "evaluate-confidence",
        help="stratify recognition samples without setting production review gates",
    )
    confidence.add_argument("--recognition", required=True)
    confidence.add_argument("--shots", required=True)
    confidence.add_argument("--output", required=True)
    confidence.set_defaults(func=_cmd_evaluate_confidence)

    pipeline_stages = subparsers.add_parser(
        "evaluate-pipeline-stages",
        help=(
            "separate tile extraction, classification, hand, discard, turn, "
            "and reconstruction evaluation"
        ),
    )
    pipeline_stages.add_argument("--recognition")
    pipeline_stages.add_argument("--grouped-events")
    pipeline_stages.add_argument("--automatic-discards")
    pipeline_stages.add_argument("--discard-actor-evaluation")
    pipeline_stages.add_argument("--discard-tile-evaluation")
    pipeline_stages.add_argument("--reconstructed")
    pipeline_stages.add_argument("--ground-truth")
    pipeline_stages.add_argument("--output", required=True)
    pipeline_stages.set_defaults(func=_cmd_evaluate_pipeline_stages)

    grouping = subparsers.add_parser(
        "group-events",
        help="merge movement-fragmented hand shots before action reconstruction",
    )
    grouping.add_argument("--shots", required=True)
    grouping.add_argument("--recognition", action="append", required=True)
    grouping.add_argument("--maximum-time-gap-seconds", type=float, default=1.0)
    grouping.add_argument("--minimum-hand-box-iou", type=float, default=0.70)
    grouping.add_argument("--start-seconds", type=float)
    grouping.add_argument("--end-seconds", type=float)
    grouping.add_argument("--output", required=True)
    grouping.set_defaults(func=_cmd_group_events)

    plates = subparsers.add_parser(
        "cluster-nameplates",
        help="cluster grouped events into the four per-game physical plate classes",
    )
    plates.add_argument("--events", required=True)
    plates.add_argument("--class-count", type=int, default=4)
    plates.add_argument("--output", required=True)
    plates.set_defaults(func=_cmd_cluster_nameplates)

    plate_classification = subparsers.add_parser(
        "classify-nameplates",
        help="classify events against stable physical plate prototypes",
    )
    plate_classification.add_argument("--events", required=True)
    plate_classification.add_argument("--prototype-classes", required=True)
    plate_classification.add_argument("--prototype-events", required=True)
    plate_classification.add_argument("--output", required=True)
    plate_classification.set_defaults(func=_cmd_classify_nameplates)

    counts = subparsers.add_parser(
        "track-visible-counts",
        help="record image-level face-count candidates without mutating rule state",
    )
    counts.add_argument("--events", required=True)
    counts.add_argument("--classes", required=True)
    counts.add_argument("--recognition", action="append", required=True)
    counts.add_argument(
        "--class-player",
        action="append",
        required=True,
        help="map a physical plate class to a player index, e.g. plate-class-1=2",
    )
    counts.add_argument("--output", required=True)
    counts.set_defaults(func=_cmd_track_visible_counts)

    reconstruct = subparsers.add_parser(
        "reconstruct", help="reconstruct legal round event sequences from observations"
    )
    reconstruct.add_argument("--input", required=True, help="normalized observation manifest")
    reconstruct.add_argument("--output", required=True)
    reconstruct.add_argument("--review-output")
    reconstruct.add_argument("--beam-width", type=int, default=64)
    reconstruct.add_argument("--maximum-expanded", type=int, default=4096)
    reconstruct.add_argument("--maximum-round-seconds", type=float, default=300.0)
    reconstruct.add_argument(
        "--discard-evidence-mismatch-penalty",
        type=float,
        default=1.0,
        help="penalty when a hand transition disagrees with observed river tile candidates",
    )
    reconstruct.set_defaults(func=_cmd_reconstruct)

    train_tile_classifier = subparsers.add_parser(
        "train-hand-tile-classifier",
        help="train the production HOG+colour SVM from classified/full images",
    )
    train_tile_classifier.add_argument(
        "--root", required=True, help="tile candidate training root"
    )
    train_tile_classifier.add_argument("--output", required=True)
    train_tile_classifier.set_defaults(func=_cmd_train_hand_tile_classifier)

    recognize = subparsers.add_parser(
        "recognize", help="classify hand-shot tiles into normalized observations"
    )
    recognize.add_argument("--shots", required=True, help="observe-round shot index")
    recognize.add_argument("--round-id", required=True)
    recognize.add_argument("--root", help="base directory for shot image paths")
    recognize.add_argument("--templates")
    recognize.add_argument("--calibration-dir")
    recognize.add_argument(
        "--classifier",
        choices=(
            "normalized-glyph",
            "glyph",
            "template",
            "embedding",
            "exemplar-embedding",
            "exemplar-pixel",
            "hog-colour-svm",
        ),
        default="normalized-glyph",
    )
    recognize.add_argument("--model")
    recognize.add_argument(
        "--hand-band-model",
        help=(
            "optional schema-v2 hierarchical hand-band model; narrows the "
            "per-shot visible-tile count hypotheses using the same shared "
            "preprocessor as training"
        ),
    )
    recognize.add_argument(
        "--require-model-provenance",
        action="store_true",
        help="deprecated; production model provenance is always required",
    )
    recognize.add_argument(
        "--count",
        action="append",
        type=int,
        choices=VALID_CONCEALED_TILE_COUNTS,
        help="visible tile count candidate; repeat for multiple counts",
    )
    recognize.add_argument(
        "--color-map",
        action="append",
        default=[],
        help="nameplate mapping such as blue=2 or green=0,3",
    )
    recognize.add_argument("--output", required=True)
    recognize.add_argument("--review-output")
    recognize.add_argument(
        "--diagnostic-dir",
        help=(
            "write per-frame/per-count single-tile crops for post-freeze "
            "diagnosis; never used as recognition input"
        ),
    )
    recognize.add_argument(
        "--tile-candidate-limit",
        type=int,
        default=3,
        help="number of tile classes retained at each physical position",
    )
    recognize.add_argument(
        "--hand-candidate-limit",
        type=int,
        default=32,
        help="number of globally combined hand hypotheses retained per shot",
    )
    recognize.add_argument(
        "--minimum-alignment-score",
        type=float,
        default=0.90,
        help="minimum ECC score for temporal hand-row aggregation",
    )
    recognize.add_argument(
        "--temporal-alignment",
        choices=("independent", "row-ecc"),
        default="row-ecc",
        help="rectify/split each frame independently or register the whole row",
    )
    recognize.add_argument(
        "--limit-shots", type=int, help="debug/smoke limit; omit for production"
    )
    recognize.add_argument(
        "--shot-id",
        action="append",
        default=[],
        help="recognize a selected shot; repeat for a stratified evaluation sample",
    )
    recognize.add_argument(
        "--exclude-recognition",
        action="append",
        default=[],
        help="skip observation IDs already present in an earlier recognition artifact",
    )
    recognize.set_defaults(func=_cmd_recognize)

    assemble = subparsers.add_parser(
        "assemble", help="assemble round recognition artifacts for reconstruction"
    )
    assemble.add_argument("--spec", required=True, help="game and round metadata JSON")
    assemble.add_argument("--recognition", action="append", required=True)
    assemble.add_argument(
        "--river-evidence",
        action="append",
        help="observe-river artifact to attach by round and observation reference",
    )
    assemble.add_argument("--output", required=True)
    assemble.add_argument("--review-output")
    assemble.set_defaults(func=_cmd_assemble)

    turn_timeline = subparsers.add_parser(
        "build-turn-timeline",
        help="build a tile-unknown raw-shaped turn sequence from video-only evidence",
    )
    turn_timeline.add_argument("--river-states", required=True)
    turn_timeline.add_argument("--call-evidence", action="append", default=[])
    turn_timeline.add_argument("--dealer", type=int, choices=range(4), required=True)
    turn_timeline.add_argument("--match-tolerance-seconds", type=float, default=2.0)
    turn_timeline.add_argument("--output", required=True)
    turn_timeline.set_defaults(func=_cmd_build_turn_timeline)

    compare_turn_timeline = subparsers.add_parser(
        "compare-turn-timeline",
        help="compare a frozen video-only turn structure with reference raw",
    )
    compare_turn_timeline.add_argument("--timeline", required=True)
    compare_turn_timeline.add_argument("--reference", required=True)
    compare_turn_timeline.add_argument("--output", required=True)
    compare_turn_timeline.set_defaults(func=_cmd_compare_turn_timeline)

    attach_turn_observations_parser = subparsers.add_parser(
        "attach-turn-observations",
        help="attach explicitly bound tile candidates to a turn timeline",
    )
    attach_turn_observations_parser.add_argument("--timeline", required=True)
    attach_turn_observations_parser.add_argument(
        "--observation", action="append", required=True
    )
    attach_turn_observations_parser.add_argument("--bindings", required=True)
    attach_turn_observations_parser.add_argument("--output", required=True)
    attach_turn_observations_parser.set_defaults(
        func=_cmd_attach_turn_observations
    )

    validate = subparsers.add_parser(
        "validate", help="independently replay and validate reconstructed events"
    )
    validate.add_argument("--input", required=True)
    validate.add_argument("--output", required=True)
    validate.set_defaults(func=_cmd_validate)

    export = subparsers.add_parser(
        "export", help="export validated reconstruction as compatible raw and evidence"
    )
    export.add_argument("--spec", required=True, help="game export metadata JSON")
    export.add_argument("--reconstructed", required=True)
    export.add_argument("--validation", required=True)
    export.add_argument("--output-dir", required=True)
    export.set_defaults(func=_cmd_export)

    fact_check = subparsers.add_parser(
        "fact-check", help="compare a frozen video-only candidate with reference raw"
    )
    fact_check.add_argument("--reconstructed", required=True)
    fact_check.add_argument("--candidate", required=True)
    fact_check.add_argument("--reference", required=True)
    fact_check.add_argument("--output", required=True)
    fact_check.add_argument("--review-output")
    fact_check.add_argument("--evidence", help="candidate evidence to promote after a clean comparison")
    fact_check.add_argument("--final-output-dir", help="write final gameId files only when the gate opens")
    fact_check.set_defaults(func=_cmd_fact_check)

    run = subparsers.add_parser(
        "run", help="run reconstruction through export from a normalized manifest"
    )
    run.add_argument("video", help="source video used to bind checkpoint hashes")
    run.add_argument("--manifest", required=True, help="normalized observation manifest")
    run.add_argument("--spec", required=True, help="game export metadata JSON")
    run.add_argument(
        "--participants",
        required=True,
        help="resolved opening_participants artifact required before reconstruction",
    )
    run.add_argument("--work-dir", required=True)
    run.add_argument("--reference", help="optional reference raw for post-freeze comparison")
    run.add_argument("--beam-width", type=int, default=64)
    run.add_argument("--maximum-expanded", type=int, default=4096)
    run.add_argument("--maximum-round-seconds", type=float, default=300.0)
    run.set_defaults(func=_cmd_run)

    identify = subparsers.add_parser("identify", help="resolve a game against schedule")
    identify.add_argument("--schedule", required=True)
    identify.add_argument("--season", default="2025-26")
    identify.add_argument(
        "--series", choices=("regular", "semifinal", "final"), default="regular"
    )
    identify.add_argument("--date", required=True)
    identify.add_argument("--match-number", required=True, type=int, choices=(1, 2))
    identify.add_argument("--team", action="append", default=[])
    identify.add_argument("--output", required=True)
    identify.set_defaults(func=_cmd_identify)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (HaihuCreatorError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
