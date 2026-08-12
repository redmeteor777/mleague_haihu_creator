from __future__ import annotations

import sys
from pathlib import Path

import pytest


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import classify_skip_ambiguous as subject  # noqa: E402


def test_confidence_route_uses_top_probability_for_every_class() -> None:
    assert subject.confidence_route("count_13_14", 0.95) == "high_confidence"
    assert subject.confidence_route("count_13_14", 0.949999) == "needs_review"
    assert subject.confidence_route("count_10_11", 0.98) == "high_confidence"
    assert subject.confidence_route("exclude", 0.95) == "high_confidence"
    assert subject.confidence_route("exclude", 0.90) == "needs_review"


def test_move_from_plan_is_resumable(tmp_path: Path) -> None:
    source_dir = tmp_path / "skip_ambiguous"
    output = tmp_path / "output"
    source_dir.mkdir()
    first = source_dir / "first.jpg"
    second = source_dir / "second.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    first_destination = output / "high_confidence/count_13_14/first.jpg"
    second_destination = output / "needs_review/count_10_11/second.jpg"
    second_destination.parent.mkdir(parents=True)
    second_destination.write_bytes(second.read_bytes())
    second.unlink()
    plan = {
        "records": [
            {
                "sourceImage": first.as_posix(),
                "sourceSize": first.stat().st_size,
                "sourceMtimeNs": first.stat().st_mtime_ns,
                "outputImage": first_destination.as_posix(),
            },
            {
                "sourceImage": second.as_posix(),
                "sourceSize": len(b"second"),
                "sourceMtimeNs": 0,
                "outputImage": second_destination.as_posix(),
            },
        ]
    }

    subject._move_from_plan(plan)

    assert not first.exists()
    assert first_destination.read_bytes() == b"first"
    assert second_destination.read_bytes() == b"second"


def test_restore_remaining_outputs_does_not_recreate_manually_moved_files(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "skip_ambiguous"
    output_root = tmp_path / "old_output"
    remaining = output_root / "needs_review/count_13_14/remaining.jpg"
    remaining.parent.mkdir(parents=True)
    remaining.write_bytes(b"remaining")
    subject._write_json(
        output_root / "classification_plan.json",
        {"schemaVersion": 1, "inputCount": 2},
    )

    summary = subject.restore_remaining_outputs(
        input_dir=input_dir, output_root=output_root
    )

    assert (input_dir / "remaining.jpg").read_bytes() == b"remaining"
    assert summary["restoredCount"] == 1
    assert summary["notRestoredBecauseNoLongerInOutput"] == 1


def test_junit_counts_reads_nested_testsuite_and_does_not_hide_errors(
    tmp_path: Path,
) -> None:
    report = tmp_path / "report.xml"
    report.write_text(
        '<testsuites><testsuite tests="3" failures="1" errors="2" skipped="0"/>'
        '<testsuite tests="4" failures="0" errors="0" skipped="1"/></testsuites>',
        encoding="utf-8",
    )

    assert subject._junit_counts(report) == {
        "tests": 7,
        "failures": 1,
        "errors": 2,
        "skipped": 1,
    }


def test_junit_counts_rejects_report_without_testsuite(tmp_path: Path) -> None:
    report = tmp_path / "report.xml"
    report.write_text("<testsuites/>", encoding="utf-8")

    with pytest.raises(ValueError, match="contains no testsuite"):
        subject._junit_counts(report)
