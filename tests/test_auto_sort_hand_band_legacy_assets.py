import hashlib
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from PIL import Image

import tools.auto_sort_hand_band_legacy_assets as module


def test_cli_can_be_started_directly() -> None:
    result = subprocess.run(
        [sys.executable, str(module.REPOSITORY_ROOT / "tools" / "auto_sort_hand_band_legacy_assets.py"), "--help"],
        cwd=module.REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "usage: auto_sort_hand_band_legacy_assets.py" in result.stdout


class _ConstantModel:
    def __init__(self, label: str) -> None:
        self.classes_ = np.asarray([label])

    def predict_proba(self, values):
        return np.ones((len(values), 1), dtype=np.float64)


def test_legacy_model_adapter_calls_existing_classifier_and_restores_globals(
    tmp_path, monkeypatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _image(input_dir / "one.jpg", (1, 2, 3))
    artifact = {
        "artifactType": "hierarchical_hand_band_classifier_prototype",
        "schemaVersion": 1,
        "qualityModel": _ConstantModel("valid_hand"),
        "lengthModel": _ConstantModel("count_13_14"),
        "reducedModel": _ConstantModel("count_4_5"),
    }
    monkeypatch.setattr(module.joblib, "load", lambda _: artifact)
    monkeypatch.setattr(
        module.classifier_module,
        "build_hand_band_model_input_from_path",
        lambda _: SimpleNamespace(quality_feature=np.zeros(3)),
    )
    original_loader = module.classifier_module._load_artifact
    original_predictor = module.classifier_module.predict_hierarchy
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"synthetic legacy model")

    result = module._classify_candidates_with_legacy_model(
        input_dir=input_dir,
        output_root=tmp_path / "output",
        model_path=model_path,
    )

    assert result["records"][0]["predictedBand"] == "count_13_14"
    assert module.classifier_module._load_artifact is original_loader
    assert module.classifier_module.predict_hierarchy is original_predictor


def _image(path: Path, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (480, 270), color).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path):
    repository = tmp_path / "repo"
    source = repository / "assets"
    samples = (
        ("count_13_14", "same.jpg", (1, 2, 3)),
        ("count_10_11", "same.jpg", (4, 5, 6)),
        ("exclude", "bad.jpg", (7, 8, 9)),
        ("b_side", "b.jpg", (10, 11, 12)),
        ("skip_ambiguous", "s.jpg", (13, 14, 15)),
    )
    records = []
    for label, filename, color in samples:
        path = source / label / filename
        sha = _image(path, color)
        records.append(
            {
                "relativePath": f"{label}/{filename}",
                "sha256": sha,
                "currentLabel": label,
            }
        )
    for label in module.OLD_LABELS:
        (source / label).mkdir(parents=True, exist_ok=True)
    manifest = repository / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "artifactType": "hand_band_training_asset_inventory",
                "sourceRoot": "assets",
                "totalFiles": len(records),
                "records": records,
            }
        ),
        encoding="utf-8",
    )
    model = repository / "model.joblib"
    model.write_bytes(b"model")
    return repository, source, manifest, model


def test_auto_sort_preserves_sources_resolves_collisions_and_summarizes(
    tmp_path, monkeypatch
) -> None:
    repository, source, manifest, model = _fixture(tmp_path)
    before = {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*")
        if path.is_file()
    }
    predicted = {
        "count_13_14": ("count_13_14", 0.99),
        "count_10_11": ("count_13_14", 0.98),
        "exclude": ("not_a_hand", 0.50),
        "b_side": ("count_7_8", 0.97),
        "skip_ambiguous": (None, 0.0),
    }
    called_labels: list[str] = []

    def fake_classifier(*, input_dir, output_root, model_path):
        label = input_dir.parent.name
        called_labels.append(label)
        records = []
        for source_path in sorted(input_dir.iterdir()):
            band, confidence = predicted[label]
            destination_band = band or "unresolved"
            group = "high_confidence" if band is not None and confidence >= 0.95 else "needs_review"
            destination = output_root / group / destination_band / source_path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
            shutil.move(source_path, destination)
            records.append(
                {
                    "sourceImage": source_path.resolve().as_posix(),
                    "sourceSha256": sha,
                    "predictedBand": band,
                    "pathConfidence": confidence,
                    "qualityProbabilities": {"valid_hand": 0.9},
                    "destinationGroup": group,
                    "destinationBand": destination_band,
                    "outputImage": destination.resolve().as_posix(),
                }
            )
        (output_root / "hierarchical_predictions.json").write_text(
            json.dumps({"records": records}), encoding="utf-8"
        )
        return {"records": records}

    final = repository / "final"
    scratch = repository / "scratch"
    payload = module.auto_sort_legacy_assets(
        manifest_path=manifest,
        model_path=model,
        final_root=final,
        scratch_root=scratch,
        repository_root=repository,
        classifier=fake_classifier,
    )

    after = {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert "count_1_2" not in called_labels
    assert payload["recordCount"] == 5
    output_names = [Path(record["outputImage"]).name for record in payload["records"]]
    assert "same.jpg" in output_names
    assert "count_13_14__same.jpg" in output_names or "count_10_11__same.jpg" in output_names
    assert all("scratch" not in record["sourceImage"] for record in payload["records"])
    assert all("scratchOutputImage" not in record for record in payload["records"])
    agreement = json.loads(
        (final / "label_agreement_summary.json").read_text(encoding="utf-8")
    )
    assert agreement["comparisonCount"] == 3
    assert agreement["agreementCount"] == 1
    assert agreement["disagreementCount"] == 2
    assert agreement["crossCountsByOldLabelAndPredictedBand"]["exclude"]["not_a_hand"] == 1
    assert agreement["comparisonNotApplicableCount"] == {
        "b_side": 1,
        "skip_ambiguous": 1,
    }
    assert not scratch.exists()
    assert json.loads((final / "source_integrity.json").read_text(encoding="utf-8"))[
        "unchanged"
    ] is True
    assert json.loads((final / "run_status.json").read_text(encoding="utf-8"))[
        "status"
    ] == "complete"


def test_failure_keeps_scratch_and_marks_run_incomplete(tmp_path) -> None:
    repository, _, manifest, model = _fixture(tmp_path)

    def failing_classifier(**kwargs):
        raise RuntimeError("synthetic classifier failure")

    final = repository / "final"
    scratch = repository / "scratch"
    try:
        module.auto_sort_legacy_assets(
            manifest_path=manifest,
            model_path=model,
            final_root=final,
            scratch_root=scratch,
            repository_root=repository,
            classifier=failing_classifier,
        )
    except RuntimeError as error:
        assert str(error) == "synthetic classifier failure"
    else:
        raise AssertionError("expected the synthetic classifier failure")

    assert scratch.exists()
    status = json.loads((final / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "incomplete"
