from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tmp/hand_band_shared_component/validation.json"
JUNIT = ROOT / "tmp/hand_band_shared_component/pytest.xml"
FULL_JUNIT = ROOT / "tmp/hand_band_shared_component/pytest_full.xml"
TESTS = (
    "tests/test_hand_band.py",
    "tests/test_tile_faces_search_region.py",
    "tests/test_hierarchical_hand_band_classifier.py",
    "tests/test_hand_recognition.py",
)
SOURCES = (
    "src/mleague_haihu_creator/hand_band.py",
    "src/mleague_haihu_creator/tile_faces.py",
    "src/mleague_haihu_creator/hand_recognition.py",
    "src/mleague_haihu_creator/cli.py",
    "tools/train_hierarchical_hand_band_classifier.py",
    "tools/classify_hand_candidates_hierarchical.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _junit_counts(path: Path) -> tuple[int, int, int]:
    root = ET.parse(path).getroot()
    suites = (root,) if root.tag == "testsuite" else tuple(root.findall("testsuite"))
    return (
        sum(int(suite.attrib.get("tests", 0)) for suite in suites),
        sum(int(suite.attrib.get("failures", 0)) for suite in suites),
        sum(int(suite.attrib.get("errors", 0)) for suite in suites),
    )


def main() -> int:
    if not JUNIT.is_file():
        raise FileNotFoundError(f"run the declared pytest command first: {JUNIT}")
    if not FULL_JUNIT.is_file():
        raise FileNotFoundError(f"run the full pytest command first: {FULL_JUNIT}")
    test_count, failure_count, error_count = _junit_counts(JUNIT)
    full_test_count, full_failure_count, full_error_count = _junit_counts(FULL_JUNIT)
    shared_api = "build_hand_band_model_input_from_path"
    training_text = (
        ROOT / "tools/train_hierarchical_hand_band_classifier.py"
    ).read_text(encoding="utf-8")
    production_text = (
        ROOT / "src/mleague_haihu_creator/hand_recognition.py"
    ).read_text(encoding="utf-8")
    payload = {
        "schemaVersion": 1,
        "artifactType": "hand_band_shared_component_validation",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": False,
        "generationCommand": (
            "python -m pytest " + " ".join(TESTS)
            + " -q --junitxml=tmp\\hand_band_shared_component\\pytest.xml; "
            "python -m pytest -q --junitxml="
            "tmp\\hand_band_shared_component\\pytest_full.xml; "
            "python tools\\verify_hand_band_shared_component.py"
        ),
        "checks": {
            "targetedTestsPassed": (
                test_count > 0 and failure_count == 0 and error_count == 0
            ),
            "fullTestsPassed": (
                full_test_count > 0
                and full_failure_count == 0
                and full_error_count == 0
            ),
            "trainingUsesSharedApi": shared_api in training_text,
            "productionUsesSharedApi": shared_api in production_text,
        },
        "testCounts": {
            "tests": test_count,
            "failures": failure_count,
            "errors": error_count,
        },
        "junitPath": JUNIT.relative_to(ROOT).as_posix(),
        "junitSha256": _sha256(JUNIT),
        "fullTestCounts": {
            "tests": full_test_count,
            "failures": full_failure_count,
            "errors": full_error_count,
        },
        "fullJunitPath": FULL_JUNIT.relative_to(ROOT).as_posix(),
        "fullJunitSha256": _sha256(FULL_JUNIT),
        "sourceSha256": {
            relative: _sha256(ROOT / relative) for relative in SOURCES
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if all(payload["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
