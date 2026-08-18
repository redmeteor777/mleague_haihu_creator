from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path


_CATALOG_VIDEO = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2}) "
    r"(?P<hour>\d{2})-(?P<minute>\d{2})-\d{2}\.mp4$"
)
_CANDIDATE = re.compile(r"^meld(?P<key>\d{8}_\d{4})_")


@dataclass(frozen=True)
class ParticipantAngleGate:
    status: str
    source_video: str | None
    players: tuple[str, ...]
    left_handed_players: tuple[str, ...]
    angle_b_possible: bool | None
    reason: str


def load_confirmed_left_handed_players(path: str | Path) -> frozenset[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("attributes", {}).get("leftHanded", {}).get("players", [])
    return frozenset(
        str(row["name"]).strip()
        for row in rows
        if row.get("confirmed") is True and str(row.get("name", "")).strip()
    )


def load_catalog_by_recording_minute(
    path: str | Path,
) -> dict[str, tuple[str, tuple[str, ...]]]:
    result: dict[str, tuple[str, tuple[str, ...]]] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            filename = str(row.get("video_filename", "")).strip()
            match = _CATALOG_VIDEO.fullmatch(filename)
            if match is None:
                continue
            key = (
                f"{match['year']}{match['month']}{match['day']}_"
                f"{match['hour']}{match['minute']}"
            )
            players = tuple(
                value.strip()
                for value in str(row.get("players", "")).split("|")
                if value.strip()
            )
            if key in result:
                raise ValueError(f"duplicate recording-minute key in catalog: {key}")
            if len(players) != 4:
                raise ValueError(f"catalog row does not contain four players: {filename}")
            result[key] = (filename, players)
    return result


def resolve_participant_angle_gate(
    candidate_name: str,
    *,
    catalog: dict[str, tuple[str, tuple[str, ...]]],
    confirmed_left_handed_players: frozenset[str],
) -> ParticipantAngleGate:
    match = _CANDIDATE.match(candidate_name)
    if match is None or match["key"] not in catalog:
        return ParticipantAngleGate(
            status="unresolved",
            source_video=None,
            players=(),
            left_handed_players=(),
            angle_b_possible=None,
            reason="candidate_source_not_resolved_in_video_catalog",
        )
    source_video, players = catalog[match["key"]]
    left_handed = tuple(
        player for player in players if player in confirmed_left_handed_players
    )
    return ParticipantAngleGate(
        status="resolved",
        source_video=source_video,
        players=players,
        left_handed_players=left_handed,
        angle_b_possible=bool(left_handed),
        reason=(
            "confirmed_left_handed_player_present"
            if left_handed
            else "confirmed_left_handed_player_absent"
        ),
    )
