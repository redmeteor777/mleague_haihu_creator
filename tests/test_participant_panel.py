from pathlib import Path

import numpy as np
from PIL import Image

from mleague_haihu_creator.participant_panel import (
    carry_forward_participant_identities,
    PanelReading,
    build_panel_ocr_sheet,
    resolve_panel_readings,
    validate_participant_artifact,
)


def test_carries_resolved_identity_and_refreshes_current_points() -> None:
    previous = {
        "artifactType": "opening_participants",
        "manualLabelsUsed": False,
        "gatePassed": True,
        "teamAssignmentMargin": 0.5,
        "minimumTeamAssignmentMargin": 0.1,
        "teamAssignment": {"ambiguous": False},
        "players": [
            {
                "seat": seat,
                "player": f"P{seat}",
                "team": team,
                "points": 25000,
                "status": "resolved",
            }
            for seat, team in enumerate(
                ("EARTH JETS", "BEAST X", "赤坂ドリブンズ", "U-NEXT Pirates")
            )
        ],
    }
    current = {
        "source": "opening_lower_player_panels",
        "manualLabelsUsed": False,
        "players": [
            {
                "seat": seat,
                "player": f"P{seat}",
                "points": 22000 + seat * 1000,
                "pointsConsensus": 0.8,
                "status": "unresolved",
            }
            for seat in range(4)
        ],
    }

    result = carry_forward_participant_identities(previous, current)

    assert result["gatePassed"] is True
    assert [value["points"] for value in result["players"]] == [
        22000,
        23000,
        24000,
        25000,
    ]
    assert all(value["status"] == "resolved" for value in result["players"])


def _reading(
    seat: int,
    team: str,
    player: str,
    points: str = "25,000",
) -> PanelReading:
    return PanelReading(
        seat=seat,
        team_raw=team,
        name_raw=player,
        points_raw=points,
        source_frame=f"frame-{seat}.jpg",
        evidence_image=f"sheet-{seat}.png",
    )


def test_resolves_four_unique_opening_participants_from_consensus() -> None:
    values = []
    rows = (
        ("KONAM面格僕楽部", "高 宮 ま り"),
        ("EXÆ山", "永 井 孝 典"),
        ("BEAST x", "中 田 花 奈"),
        ("セ カ サ ミ ー フ ェ ニ ッ ク ス", "竹 内 元 太"),
    )
    for _ in range(3):
        values.extend(
            _reading(seat, team, player)
            for seat, (team, player) in enumerate(rows)
        )

    result = resolve_panel_readings(
        values,
        candidate_teams=(
            "KONAMI麻雀格闘倶楽部",
            "EX風林火山",
            "BEAST X",
            "セガサミーフェニックス",
        ),
    )

    assert result["gatePassed"] is True
    assert [value["player"] for value in result["players"]] == [
        "高宮まり",
        "永井孝典",
        "中田花奈",
        "竹内元太",
    ]
    assert [value["team"] for value in result["players"]] == [
        "KONAMI麻雀格闘倶楽部",
        "EX風林火山",
        "BEAST X",
        "セガサミーフェニックス",
    ]
    assert [value["points"] for value in result["players"]] == [25000] * 4
    assert [value["wind"] for value in result["players"]] == [
        "東家", "南家", "西家", "北家"
    ]
    assert result["manualLabelsUsed"] is False


def test_does_not_pass_when_a_player_name_is_not_resolved() -> None:
    values = []
    for _ in range(3):
        values.extend(
            (
                _reading(0, "KONAMI", "高宮まり"),
                _reading(1, "EX風林火山", "永井孝典"),
                _reading(2, "BEAST X", ""),
                _reading(3, "フェニックス", "竹内元太"),
            )
        )

    result = resolve_panel_readings(values)

    assert result["gatePassed"] is False
    assert result["players"][2]["status"] == "unresolved"
    assert "player_name_not_resolved" in result["players"][2]["reasons"]


def test_groups_one_character_name_ocr_substitutions() -> None:
    readings = []
    variants = (
        ("石井一馬", "石井一馬", "石井一馬"),
        ("下石戟", "下石戟", "下石朝"),
        ("園田賢", "園田賢", "園田覧"),
        ("鈴木優", "鈴木優", "鈴木優"),
    )
    teams = ("EARTH JETS", "BEAST X", "赤坂ドリブンズ", "U-NEXT Pirates")
    for observation in range(3):
        readings.extend(
            _reading(seat, teams[seat], variants[seat][observation])
            for seat in range(4)
        )

    result = resolve_panel_readings(readings, candidate_teams=teams)

    assert result["gatePassed"] is True
    assert result["players"][1]["player"] == "下石戟"
    assert result["players"][1]["playerVotes"] == 3
    assert result["players"][1]["playerExactVotes"] == 2


def test_does_not_pass_an_ambiguous_team_assignment(monkeypatch) -> None:
    scores = {
        ("s0", "KONAMI麻雀格闘倶楽部"): 0.8,
        ("s0", "EX風林火山"): 0.8,
        ("s1", "KONAMI麻雀格闘倶楽部"): 0.8,
        ("s1", "EX風林火山"): 0.8,
        ("s2", "BEAST X"): 0.9,
        ("s3", "セガサミーフェニックス"): 0.9,
    }
    monkeypatch.setattr(
        "mleague_haihu_creator.participant_panel._team_similarity",
        lambda observed, team: scores.get((observed, team), 0.4),
    )
    values = []
    for _ in range(3):
        values.extend(
            _reading(seat, f"s{seat}", player)
            for seat, player in enumerate(
                ("高宮まり", "永井孝典", "中田花奈", "竹内元太")
            )
        )

    result = resolve_panel_readings(
        values,
        candidate_teams=(
            "KONAMI麻雀格闘倶楽部",
            "EX風林火山",
            "BEAST X",
            "セガサミーフェニックス",
        ),
    )

    assert result["teamAssignmentMargin"] == 0.0
    assert result["teamAssignment"]["ambiguous"] is True
    assert result["gatePassed"] is False
    assert all(
        "ambiguous_team_assignment" in player["reasons"]
        for player in result["players"]
    )


def test_participant_artifact_validation_rejects_self_reported_ambiguous_gate() -> None:
    payload = {
        "artifactType": "opening_participants",
        "manualLabelsUsed": False,
        "gatePassed": True,
        "teamAssignmentMargin": 0.0,
        "minimumTeamAssignmentMargin": 0.1,
        "teamAssignment": {"ambiguous": True},
        "players": [
            {
                "seat": seat,
                "player": f"P{seat}",
                "team": team,
                "points": 25000,
                "status": "resolved",
            }
            for seat, team in enumerate(
                (
                    "KONAMI麻雀格闘倶楽部",
                    "EX風林火山",
                    "BEAST X",
                    "セガサミーフェニックス",
                )
            )
        ],
    }

    result = validate_participant_artifact(payload)

    assert result["gatePassed"] is False
    assert "team_assignment_is_ambiguous_or_unspecified" in result["reasons"]


def test_builds_twelve_isolated_ocr_cells(tmp_path: Path) -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[50:100] = (200, 100, 50)
    rois = (
        (0.0, 0.5, 0.25, 1.0),
        (0.25, 0.5, 0.50, 1.0),
        (0.50, 0.5, 0.75, 1.0),
        (0.75, 0.5, 1.00, 1.0),
    )

    path, cells = build_panel_ocr_sheet(
        image,
        tmp_path / "sheet.png",
        team_rois=rois,
        name_rois=rois,
        points_rois=rois,
    )

    with Image.open(path) as result:
        assert result.size == (2048, 800)
    assert len(cells) == 12
    assert cells["0:team"] == (0, 0, 760, 200)
    assert cells["3:points"] == (1480, 600, 568, 200)
