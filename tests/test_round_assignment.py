import csv
import json
from pathlib import Path

import pytest

from mleague_haihu_creator.round_assignment import (
    assign_round_information,
    build_round_observations_from_scene_scan,
)


def _ledger(tmp_path: Path) -> Path:
    image = tmp_path / "images" / "t_000000.000.jpg"
    image.parent.mkdir()
    image.write_bytes(b"jpg")
    path = tmp_path / "snapshots.csv"
    path.write_text(
        "snapshot_id,round_id,honba,scene_type,video_time,image_path\n"
        "s0,,,unknown,0.000,images/t_000000.000.jpg\n"
        "s1,,,unknown,1.000,images/t_000000.000.jpg\n",
        encoding="utf-8-sig",
    )
    return path


def test_assign_round_updates_canonical_ledger_and_audit(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    observations = tmp_path / "rounds.json"
    observations.write_text(json.dumps({"observations": [{
        "startTime": 0, "endTime": 0.5, "roundId": "1z1-0", "honba": 0,
        "source": "test", "status": "resolved",
    }]}), encoding="utf-8")
    audit = tmp_path / "audit.json"
    result = assign_round_information(ledger, observations, audit_path=audit)
    assert result["updatedRowCount"] == 1
    assert result["unresolvedRowCount"] == 1
    with ledger.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["round_id"] == "1z1-0"
    assert rows[0]["round_status"] == "resolved"
    assert rows[0]["honba_source"] == "test"
    assert rows[0]["honba_status"] == "resolved"
    assert rows[1]["round_status"] == "unresolved"
    assert json.loads(audit.read_text(encoding="utf-8"))["afterSha256"] == result["afterSha256"]


def test_assign_round_rejects_round_honba_mismatch_without_mutating(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    before = ledger.read_bytes()
    observations = tmp_path / "rounds.json"
    observations.write_text(json.dumps({"observations": [{
        "startTime": 0, "endTime": 2, "roundId": "1z1-0", "honba": 1,
        "source": "test",
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        assign_round_information(ledger, observations)
    assert ledger.read_bytes() == before


def test_build_round_observations_from_scene_scan_uses_confirmed_transitions(tmp_path: Path) -> None:
    scenes = tmp_path / "scenes.json"
    scenes.write_text(json.dumps({
        "roundTransitions": [
            {"roundCluster": 1, "candidateStartSeconds": 10.0,
             "expectedRoundId": "1z1-0", "expectedHonba": 0,
             "roundLabelSource": "ocr"},
            {"roundCluster": 2, "candidateStartSeconds": 20.0,
             "expectedRoundId": "1z2-0", "expectedHonba": 0,
             "roundLabelSource": "ocr"},
        ],
        "intervals": [{"endSeconds": 30.0}],
    }), encoding="utf-8")
    result = build_round_observations_from_scene_scan(
        scenes, time_offset=100.0, end_time=140.0
    )
    assert result["observations"][0]["endTime"] == 120.0
    assert result["observations"][1]["endTime"] == 140.0
    assert result["observations"][0]["source"] == "scene_scan_round_ocr"


def test_build_round_observations_preserves_honba_provenance(tmp_path: Path) -> None:
    scenes = tmp_path / "scenes.json"
    scenes.write_text(json.dumps({
        "roundTransitions": [{
            "roundCluster": 1, "candidateStartSeconds": 0.0,
            "expectedRoundId": "1z1-1", "expectedHonba": 1,
            "roundLabelSource": "ocr", "honbaSource": "honba_signature",
        }],
        "intervals": [{"endSeconds": 2.0}],
    }), encoding="utf-8")
    result = build_round_observations_from_scene_scan(scenes)
    assert result["observations"][0]["honbaSource"] == "honba_signature"
