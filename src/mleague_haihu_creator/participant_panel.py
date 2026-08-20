from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import permutations
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Iterable, Mapping, Sequence
import unicodedata

import cv2
import numpy as np
from PIL import Image

from .artifacts import read_json, write_json_atomic
from .player_panel import (
    NormalizedBox,
    extract_normalized_patch,
    player_panel_presence_score,
)
from .season_profile import BroadcastVisionProfile
from .teams import CANONICAL_TEAMS


_SEAT_NAMES = ("east", "south", "west", "north")
_SEAT_NAMES_JA = ("東家", "南家", "西家", "北家")
_JAPANESE_RUN = re.compile(r"[一-龯々〆ヵヶぁ-んァ-ヴー]+")
_TEAM_ALIASES: dict[str, tuple[str, ...]] = {
    "EARTH JETS": ("EARTH JETS", "アースジェッツ", "JETS"),
    "赤坂ドリブンズ": ("赤坂ドリブンズ", "ドリブンズ"),
    "EX風林火山": ("EX風林火山", "風林火山"),
    "KADOKAWAサクラナイツ": (
        "KADOKAWAサクラナイツ",
        "サクラナイツ",
    ),
    "KONAMI麻雀格闘倶楽部": (
        "KONAMI麻雀格闘倶楽部",
        "KONAMI",
        "麻雀格闘倶楽部",
    ),
    "渋谷ABEMAS": ("渋谷ABEMAS", "ABEMAS", "渋谷アベマズ"),
    "セガサミーフェニックス": (
        "セガサミーフェニックス",
        "フェニックス",
    ),
    "TEAM RAIDEN / 雷電": ("TEAM RAIDEN", "雷電"),
    "BEAST X": ("BEAST X", "BEAST", "ビースト"),
    "U-NEXT Pirates": ("U-NEXT Pirates", "Pirates", "パイレーツ"),
}


@dataclass(frozen=True)
class PanelReading:
    seat: int
    team_raw: str
    name_raw: str
    points_raw: str
    source_frame: str
    evidence_image: str
    name_evidence_image: str | None = None


def _text_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^0-9a-z一-龯々〆ヵヶぁ-んァ-ヴー]+", "", normalized)


def _team_similarity(observed: str, canonical: str) -> float:
    key = _text_key(observed)
    if not key:
        return 0.0
    return max(
        SequenceMatcher(None, key, _text_key(alias)).ratio()
        for alias in _TEAM_ALIASES[canonical]
    )


def _normalize_player_name(value: str) -> str | None:
    runs = _JAPANESE_RUN.findall(unicodedata.normalize("NFKC", value))
    if not runs:
        return None
    joined = "".join(runs)
    return joined if len(joined) >= 2 else None


def _normalize_points(value: str) -> int | None:
    digits = "".join(re.findall(r"[0-9]", unicodedata.normalize("NFKC", value)))
    if not digits:
        return None
    points = int(digits)
    return points if 0 <= points <= 100_000 else None


def _consensus(values: Iterable[Any]) -> tuple[Any | None, int, int, float]:
    materialized = [value for value in values if value is not None]
    if not materialized:
        return None, 0, 0, 0.0
    value, count = Counter(materialized).most_common(1)[0]
    return value, count, len(materialized), count / len(materialized)


def _name_consensus(
    values: Iterable[str | None],
    *,
    minimum_similarity: float = 0.65,
) -> tuple[str | None, int, int, float, int]:
    """Cluster small OCR substitutions without injecting a name roster."""

    materialized = [value for value in values if value is not None]
    if not materialized:
        return None, 0, 0, 0.0, 0
    exact_counts = Counter(materialized)
    first_position = {
        value: materialized.index(value) for value in exact_counts
    }
    ranked = []
    for candidate, exact_count in exact_counts.items():
        similarities = [
            SequenceMatcher(None, candidate, observed).ratio()
            for observed in materialized
        ]
        support = sum(value >= minimum_similarity for value in similarities)
        similarity_total = sum(
            value for value in similarities if value >= minimum_similarity
        )
        ranked.append(
            (
                support,
                exact_count,
                similarity_total,
                -first_position[candidate],
                candidate,
            )
        )
    support, exact_count, _, _, selected = max(ranked)
    return (
        selected,
        support,
        len(materialized),
        support / len(materialized),
        exact_count,
    )


def _fit_patch(
    canvas: np.ndarray,
    patch: np.ndarray,
    *,
    left: int,
    top: int,
    width: int,
    height: int,
    padding: int = 14,
) -> None:
    available_width = width - padding * 2
    available_height = height - padding * 2
    scale = min(
        available_width / patch.shape[1],
        available_height / patch.shape[0],
    )
    resized = cv2.resize(
        patch,
        (
            max(1, round(patch.shape[1] * scale)),
            max(1, round(patch.shape[0] * scale)),
        ),
        interpolation=cv2.INTER_LANCZOS4,
    )
    y = top + (height - resized.shape[0]) // 2
    x = left + (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized


def build_panel_ocr_sheet(
    rgb: np.ndarray,
    output_path: str | Path,
    *,
    team_rois: Sequence[NormalizedBox],
    name_rois: Sequence[NormalizedBox],
    points_rois: Sequence[NormalizedBox],
) -> tuple[Path, dict[str, tuple[int, int, int, int]]]:
    """Build one OCR image containing twelve isolated, enlarged cells."""

    if not (len(team_rois) == len(name_rois) == len(points_rois) == 4):
        raise ValueError("team, name and points ROIs must each contain four seats")
    widths = {"team": 760, "name": 720, "points": 568}
    row_height = 200
    lefts = {"team": 0, "name": widths["team"], "points": 1480}
    canvas = np.zeros((row_height * 4, sum(widths.values()), 3), dtype=np.uint8)
    cells: dict[str, tuple[int, int, int, int]] = {}
    for seat in range(4):
        top = seat * row_height
        for field, rois in (
            ("team", team_rois),
            ("name", name_rois),
            ("points", points_rois),
        ):
            left = lefts[field]
            width = widths[field]
            cells[f"{seat}:{field}"] = (left, top, width, row_height)
            _fit_patch(
                canvas,
                extract_normalized_patch(rgb, rois[seat]),
                left=left,
                top=top,
                width=width,
                height=row_height,
            )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(target)
    return target, cells


def build_single_ocr_patch(
    rgb: np.ndarray,
    output_path: str | Path,
    *,
    roi: NormalizedBox,
    width: int = 940,
    height: int = 244,
) -> Path:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    _fit_patch(
        canvas,
        extract_normalized_patch(rgb, roi),
        left=0,
        top=0,
        width=width,
        height=height,
        padding=20,
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(target)
    return target


def windows_ocr(image_path: str | Path) -> dict[str, Any]:
    script = Path(__file__).resolve().parents[2] / "scripts" / "windows_ocr.ps1"
    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-ImagePath",
            str(Path(image_path).resolve()),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
    )
    return json.loads(completed.stdout)


def _cell_text(
    ocr_payload: dict[str, Any],
    cell: tuple[int, int, int, int],
) -> str:
    left, top, width, height = cell
    selected: list[tuple[float, float, str]] = []
    for line in ocr_payload.get("lines", []):
        for word in line.get("words", []):
            x = float(word["x"]) + float(word["width"]) / 2
            y = float(word["y"]) + float(word["height"]) / 2
            if left <= x < left + width and top <= y < top + height:
                selected.append((y, x, str(word["text"])))
    selected.sort(key=lambda value: (round(value[0] / 20), value[1]))
    return "".join(value[2] for value in selected)


def read_panel_frame(
    image_path: str | Path,
    evidence_path: str | Path,
    *,
    profile: BroadcastVisionProfile,
    ocr_reader: Callable[[str | Path], dict[str, Any]] = windows_ocr,
) -> list[PanelReading]:
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    sheet, cells = build_panel_ocr_sheet(
        rgb,
        evidence_path,
        team_rois=profile.player_panel_team_rois,
        name_rois=profile.player_panel_name_rois,
        points_rois=profile.player_panel_points_rois,
    )
    payload = ocr_reader(sheet)
    readings = []
    for seat in range(4):
        # Names are deliberately isolated per seat.  Windows OCR can merge or
        # substitute similarly sized Japanese glyphs when four name rows share
        # one recognition canvas, while the same crop is stable in isolation.
        name_path = sheet.with_name(f"{sheet.stem}_name_{seat}{sheet.suffix}")
        build_single_ocr_patch(
            rgb,
            name_path,
            roi=profile.player_panel_name_rois[seat],
        )
        name_payload = ocr_reader(name_path)
        name_words = [
            str(word["text"])
            for line in name_payload.get("lines", [])
            for word in line.get("words", [])
        ]
        readings.append(
            PanelReading(
                seat=seat,
                team_raw=_cell_text(payload, cells[f"{seat}:team"]),
                name_raw="".join(name_words),
                points_raw=_cell_text(payload, cells[f"{seat}:points"]),
                source_frame=str(image_path),
                evidence_image=str(sheet),
                name_evidence_image=str(name_path),
            )
        )
    return readings


def _assign_teams(
    readings: Sequence[PanelReading],
    candidates: Sequence[str],
) -> tuple[
    tuple[str, ...],
    tuple[float, ...],
    float,
    tuple[str, ...] | None,
    float | None,
]:
    if len(set(candidates)) < 4:
        raise ValueError("at least four unique candidate teams are required")
    per_seat = [
        [value.team_raw for value in readings if value.seat == seat and value.team_raw]
        for seat in range(4)
    ]

    def seat_score(seat: int, team: str) -> float:
        values = [_team_similarity(value, team) for value in per_seat[seat]]
        return sum(values) / len(values) if values else 0.0

    ranked: list[tuple[float, tuple[str, ...], tuple[float, ...]]] = []
    for assignment in permutations(candidates, 4):
        scores = tuple(seat_score(seat, team) for seat, team in enumerate(assignment))
        ranked.append((sum(scores), assignment, scores))
    ranked.sort(key=lambda value: value[0], reverse=True)
    best = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    margin = best[0] - runner_up[0] if runner_up is not None else best[0]
    return (
        best[1],
        best[2],
        margin,
        runner_up[1] if runner_up is not None else None,
        runner_up[0] if runner_up is not None else None,
    )


def resolve_panel_readings(
    readings: Sequence[PanelReading],
    *,
    candidate_teams: Sequence[str] = CANONICAL_TEAMS,
    minimum_observations: int = 3,
    minimum_consensus: float = 0.60,
    minimum_team_score: float = 0.30,
    minimum_team_assignment_margin: float = 0.10,
) -> dict[str, Any]:
    if not readings:
        raise ValueError("at least one panel reading is required")
    (
        teams,
        team_scores,
        assignment_margin,
        runner_up_teams,
        runner_up_total,
    ) = _assign_teams(readings, tuple(candidate_teams))
    team_assignment_ambiguous = (
        assignment_margin < minimum_team_assignment_margin
    )
    players = []
    for seat in range(4):
        seat_readings = [value for value in readings if value.seat == seat]
        (
            name,
            name_votes,
            name_total,
            name_ratio,
            name_exact_votes,
        ) = _name_consensus(
            _normalize_player_name(value.name_raw) for value in seat_readings
        )
        points, point_votes, point_total, point_ratio = _consensus(
            _normalize_points(value.points_raw) for value in seat_readings
        )
        reasons = []
        if len(seat_readings) < minimum_observations:
            reasons.append("insufficient_panel_observations")
        if name is None or name_ratio < minimum_consensus:
            reasons.append("player_name_not_resolved")
        if points is None or point_ratio < minimum_consensus:
            reasons.append("points_not_resolved")
        if team_scores[seat] < minimum_team_score:
            reasons.append("team_not_resolved")
        if team_assignment_ambiguous:
            reasons.append("ambiguous_team_assignment")
        players.append(
            {
                "seat": seat,
                "seatName": _SEAT_NAMES[seat],
                "wind": _SEAT_NAMES_JA[seat],
                "panelIndex": seat,
                "team": teams[seat] if team_scores[seat] >= minimum_team_score else None,
                "teamScore": round(team_scores[seat], 6),
                "player": name,
                "playerVotes": name_votes,
                "playerExactVotes": name_exact_votes,
                "playerObservationCount": name_total,
                "playerConsensus": round(name_ratio, 6),
                "playerConsensusMethod": "fuzzy_ocr_variant_cluster",
                "points": points,
                "pointsVotes": point_votes,
                "pointsObservationCount": point_total,
                "pointsConsensus": round(point_ratio, 6),
                "status": "resolved" if not reasons else "unresolved",
                "reasons": reasons,
            }
        )
    names = [value["player"] for value in players]
    if [value.get("wind") for value in players] != list(_SEAT_NAMES_JA):
        for value in players:
            value["status"] = "unresolved"
            value["reasons"].append("wind_assignment_is_not_ordered")
    if None not in names and len(set(names)) != 4:
        for value in players:
            value["status"] = "unresolved"
            value["reasons"].append("player_names_not_unique")
    all_resolved = all(value["status"] == "resolved" for value in players)
    return {
        "schemaVersion": 1,
        "artifactType": "opening_participants",
        "source": "opening_lower_player_panels",
        "players": players,
        "status": "resolved" if all_resolved else "unresolved",
        "gatePassed": all_resolved,
        "teamAssignmentMargin": round(assignment_margin, 6),
        "minimumTeamAssignmentMargin": minimum_team_assignment_margin,
        "teamAssignment": {
            "selected": list(teams),
            "totalScore": round(sum(team_scores), 6),
            "runnerUp": list(runner_up_teams) if runner_up_teams else None,
            "runnerUpTotalScore": (
                round(runner_up_total, 6) if runner_up_total is not None else None
            ),
            "ambiguous": team_assignment_ambiguous,
        },
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
    }


def validate_participant_artifact(
    payload: Mapping[str, Any],
    *,
    spec: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Independently validate the participant gate before downstream use."""

    reasons: list[str] = []
    if payload.get("artifactType") != "opening_participants":
        reasons.append("wrong_artifact_type")
    if payload.get("manualLabelsUsed") is not False:
        reasons.append("manual_labels_present_or_unspecified")
    players = list(payload.get("players", []))
    if len(players) != 4:
        reasons.append("participant_count_is_not_four")
    seats = [value.get("seat") for value in players]
    if seats != [0, 1, 2, 3]:
        reasons.append("participant_seats_are_not_ordered_0_to_3")
    names = [value.get("player") for value in players]
    teams = [value.get("team") for value in players]
    points = [value.get("points") for value in players]
    if len(players) == 4 and (
        any(not isinstance(value, str) or not value for value in names)
        or len(set(names)) != 4
    ):
        reasons.append("participant_names_are_not_four_unique_values")
    if len(players) == 4 and (
        any(value not in CANONICAL_TEAMS for value in teams)
        or len(set(teams)) != 4
    ):
        reasons.append("participant_teams_are_not_four_unique_canonical_values")
    winds = [value.get("wind") for value in players]
    if any("wind" in value for value in players) and winds != list(_SEAT_NAMES_JA):
        reasons.append("participant_winds_are_not_ordered_east_south_west_north")
    if len(players) == 4 and any(
        not isinstance(value, int) or isinstance(value, bool) for value in points
    ):
        reasons.append("participant_points_are_not_four_integers")
    if any(value.get("status") != "resolved" for value in players):
        reasons.append("one_or_more_participants_are_unresolved")
    if payload.get("teamAssignment", {}).get("ambiguous") is not False:
        reasons.append("team_assignment_is_ambiguous_or_unspecified")
    margin = payload.get("teamAssignmentMargin")
    minimum_margin = payload.get("minimumTeamAssignmentMargin")
    if (
        not isinstance(margin, (int, float))
        or not isinstance(minimum_margin, (int, float))
        or margin < minimum_margin
    ):
        reasons.append("team_assignment_margin_gate_failed")
    if payload.get("gatePassed") is not True:
        reasons.append("producer_gate_is_closed")

    if spec is not None and len(players) == 4:
        spec_players = list(spec.get("players", []))
        if len(spec_players) != 4:
            reasons.append("export_spec_player_count_is_not_four")
        else:
            for seat, (observed, expected) in enumerate(
                zip(players, spec_players, strict=True)
            ):
                if observed.get("player") != expected.get("name"):
                    reasons.append(f"spec_player_name_mismatch_at_seat_{seat}")
                if observed.get("team") != expected.get("team"):
                    reasons.append(f"spec_player_team_mismatch_at_seat_{seat}")
        spec_rounds = list(spec.get("rounds", []))
        if spec_rounds and list(spec_rounds[0].get("scoresBefore", [])) != points:
            reasons.append("spec_opening_points_mismatch")

    if manifest is not None and len(players) == 4:
        manifest_rounds = list(manifest.get("rounds", []))
        if not manifest_rounds:
            reasons.append("manifest_contains_no_rounds")
        elif list(manifest_rounds[0].get("scoresBefore", [])) != points:
            reasons.append("manifest_opening_points_mismatch")

    return {
        "schemaVersion": 1,
        "artifactType": "participant_gate_validation",
        "gatePassed": not reasons,
        "reasons": reasons,
        "manualLabelsUsed": False,
    }


def extract_opening_participants(
    action_index_path: str | Path,
    output_path: str | Path,
    evidence_dir: str | Path,
    *,
    profile: BroadcastVisionProfile,
    candidate_teams: Sequence[str] = CANONICAL_TEAMS,
    maximum_frames: int = 5,
    minimum_frame_gap_seconds: float = 0.50,
    ocr_reader: Callable[[str | Path], dict[str, Any]] = windows_ocr,
) -> Path:
    index_path = Path(action_index_path)
    action_index = read_json(index_path)
    root = index_path.parent
    evidence_root = Path(evidence_dir)
    selected: list[tuple[dict[str, Any], Path]] = []
    last_timestamp: float | None = None
    for frame in action_index.get("frames", []):
        timestamp = float(frame["timestampSeconds"])
        if (
            last_timestamp is not None
            and timestamp - last_timestamp < minimum_frame_gap_seconds
        ):
            continue
        image_path = root / str(frame["image"])
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        score = player_panel_presence_score(
            rgb,
            score_rois=profile.player_panel_score_rois,
            accent_rois=profile.player_panel_accent_rois,
            minimum_accent_fraction=profile.minimum_player_panel_accent_fraction,
        )
        if score < profile.minimum_panel_presence_score:
            continue
        selected.append((frame, image_path))
        last_timestamp = timestamp
        if len(selected) >= maximum_frames:
            break
    readings: list[PanelReading] = []
    evidence_refs = []
    for sequence, (frame, image_path) in enumerate(selected, start=1):
        evidence_path = evidence_root / f"panel_ocr_{sequence:02d}.png"
        readings.extend(
            read_panel_frame(
                image_path,
                evidence_path,
                profile=profile,
                ocr_reader=ocr_reader,
            )
        )
        evidence_refs.append(
            {
                "timestampSeconds": frame["timestampSeconds"],
                "sourceFrame": str(image_path),
                "ocrSheet": str(evidence_path),
                "nameOcrSheets": [
                    str(
                        evidence_path.with_name(
                            f"{evidence_path.stem}_name_{seat}"
                            f"{evidence_path.suffix}"
                        )
                    )
                    for seat in range(4)
                ],
            }
        )
    if not readings:
        result = {
            "schemaVersion": 1,
            "artifactType": "opening_participants",
            "source": "opening_lower_player_panels",
            "players": [],
            "status": "unresolved",
            "gatePassed": False,
            "reason": "no_valid_four_player_panel_frames",
            "manualLabelsUsed": False,
        }
    else:
        result = resolve_panel_readings(
            readings,
            candidate_teams=candidate_teams,
            minimum_team_assignment_margin=(
                profile.minimum_team_assignment_margin
            ),
        )
    result["evidence"] = evidence_refs
    result["frameSelection"] = {
        "method": "chronological_panel_presence_with_temporal_spacing",
        "selectedFrameCount": len(selected),
        "maximumFrames": maximum_frames,
        "minimumFrameGapSeconds": minimum_frame_gap_seconds,
        "manualLabelsUsed": False,
    }
    result["rawReadings"] = [
        {
            "seat": value.seat,
            "team": value.team_raw,
            "player": value.name_raw,
            "points": value.points_raw,
            "sourceFrame": value.source_frame,
            "evidenceImage": value.evidence_image,
            "nameEvidenceImage": value.name_evidence_image,
        }
        for value in readings
    ]
    return write_json_atomic(output_path, result)


def carry_forward_participant_identities(
    previous: Mapping[str, Any],
    current_observation: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep fixed match identities while refreshing round-opening points."""

    previous_gate = validate_participant_artifact(previous)
    reasons: list[str] = []
    if not previous_gate["gatePassed"]:
        reasons.append("previous_participant_gate_is_closed")
    if current_observation.get("manualLabelsUsed") is not False:
        reasons.append("current_observation_has_manual_labels")
    previous_players = list(previous.get("players", []))
    current_players = list(current_observation.get("players", []))
    if len(current_players) != 4 or [p.get("seat") for p in current_players] != [
        0,
        1,
        2,
        3,
    ]:
        reasons.append("current_observation_has_no_ordered_four_seats")

    players: list[dict[str, Any]] = []
    if not reasons:
        for old, new in zip(previous_players, current_players, strict=True):
            if new.get("player") != old.get("player"):
                reasons.append(
                    f"current_player_name_mismatch_at_seat_{old['seat']}"
                )
                continue
            points = new.get("points")
            consensus = new.get("pointsConsensus")
            if (
                not isinstance(points, int)
                or isinstance(points, bool)
                or not isinstance(consensus, (int, float))
                or float(consensus) < 0.60
            ):
                reasons.append(
                    f"current_points_unstable_at_seat_{old['seat']}"
                )
                continue
            players.append(
                {
                    **old,
                    "wind": old.get("wind", _SEAT_NAMES_JA[old["seat"]]),
                    "points": points,
                    "pointsVotes": new.get("pointsVotes"),
                    "pointsObservationCount": new.get(
                        "pointsObservationCount"
                    ),
                    "pointsConsensus": consensus,
                    "status": "resolved",
                    "reasons": [],
                    "identitySource": "previous_resolved_round",
                    "pointsSource": "current_round_opening_panel_ocr",
                }
            )

    gate_passed = not reasons and len(players) == 4
    return {
        "schemaVersion": 1,
        "artifactType": "opening_participants",
        "source": "carried_identity_with_current_opening_points",
        "players": players,
        "status": "resolved" if gate_passed else "unresolved",
        "gatePassed": gate_passed,
        "reason": None if gate_passed else "; ".join(reasons),
        "teamAssignmentMargin": previous.get("teamAssignmentMargin"),
        "minimumTeamAssignmentMargin": previous.get(
            "minimumTeamAssignmentMargin"
        ),
        "teamAssignment": {"ambiguous": False},
        "identityCarryForward": {
            "previousArtifactSource": previous.get("source"),
            "currentObservationSource": current_observation.get("source"),
            "nameEqualityRequired": True,
            "minimumPointsConsensus": 0.60,
            "manualLabelsUsed": False,
        },
        "manualLabelsUsed": False,
    }
