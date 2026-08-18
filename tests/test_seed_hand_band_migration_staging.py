import hashlib
import json

from PIL import Image

import tools.seed_hand_band_migration_staging as module


def _image(path, color) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (480, 270), color).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_seed_staging_applies_priority_and_preserves_sources(tmp_path) -> None:
    repository = tmp_path / "repo"
    source = repository / "tmp/hand_label_material/sort_by_count"
    sha_a = _image(source / "count_13_14/a.jpg", (1, 2, 3))
    (source / "count_10_11/a.jpg").parent.mkdir(parents=True)
    (source / "count_10_11/a.jpg").write_bytes(
        (source / "count_13_14/a.jpg").read_bytes()
    )
    sha_exclude = _image(source / "exclude/bad.jpg", (4, 5, 6))
    sha_b = _image(source / "b_side/b.jpg", (7, 8, 9))
    before = {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*")
        if path.is_file()
    }
    records = [
        {
            "relativePath": "count_13_14/a.jpg",
            "sha256": sha_a,
            "currentLabel": "count_13_14",
            "duplicateGroupId": 1,
            "contaminationFlag": False,
            "contaminationReason": None,
        },
        {
            "relativePath": "count_10_11/a.jpg",
            "sha256": sha_a,
            "currentLabel": "count_10_11",
            "duplicateGroupId": 1,
            "contaminationFlag": False,
            "contaminationReason": None,
        },
        {
            "relativePath": "exclude/bad.jpg",
            "sha256": sha_exclude,
            "currentLabel": "exclude",
            "duplicateGroupId": None,
            "contaminationFlag": True,
            "contaminationReason": "unexpected_dimensions",
        },
        {
            "relativePath": "b_side/b.jpg",
            "sha256": sha_b,
            "currentLabel": "b_side",
            "duplicateGroupId": None,
            "contaminationFlag": False,
            "contaminationReason": None,
        },
    ]
    manifest = repository / "tmp/inventory/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "artifactType": "hand_band_training_asset_inventory",
                "sourceRoot": "tmp/hand_label_material/sort_by_count",
                "totalFiles": len(records),
                "records": records,
            }
        ),
        encoding="utf-8",
    )
    output = repository / "tmp/migration"

    summary = module.seed_staging(
        manifest_path=manifest, output_root=output, repository_root=repository
    )

    assert summary["manifestTotalFiles"] == 4
    assert summary["manualLabelsUsed"] is True
    assert summary["automaticEvaluationEligible"] is False
    assert summary["goalDecisionEligible"] is False
    assert summary["contaminationExcludedCount"] == 1
    assert summary["duplicatesSuppressedCount"] == 1
    assert summary["copiedCount"] == 2
    assert summary["bucketCounts"]["count_10_11_a"] == 1
    assert summary["bucketCounts"]["b_side_pending_count_review"] == 1
    assert all((output / "staging" / bucket).is_dir() for bucket in module.BUCKETS)
    suppressed = json.loads(
        (output / "duplicates_suppressed.json").read_text(encoding="utf-8")
    )
    assert suppressed[0]["representativeRelativePath"] == "count_10_11/a.jpg"
    after = {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*")
        if path.is_file()
    }
    assert after == before
    integrity = json.loads(
        (output / "source_integrity.json").read_text(encoding="utf-8")
    )
    assert integrity["checkedCount"] == 4
    assert integrity["changedCount"] == 0
    assert integrity["unchanged"] is True


def test_seed_staging_avoids_same_name_collision(tmp_path) -> None:
    repository = tmp_path / "repo"
    source = repository / "assets"
    first_sha = _image(source / "count_13_14/nested/same.jpg", (1, 1, 1))
    second_sha = _image(source / "count_13_14/other/same.jpg", (2, 2, 2))
    records = [
        {
            "relativePath": "count_13_14/nested/same.jpg",
            "sha256": first_sha,
            "currentLabel": "count_13_14",
            "duplicateGroupId": None,
            "contaminationFlag": False,
        },
        {
            "relativePath": "count_13_14/other/same.jpg",
            "sha256": second_sha,
            "currentLabel": "count_13_14",
            "duplicateGroupId": None,
            "contaminationFlag": False,
        },
    ]
    manifest = repository / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "artifactType": "hand_band_training_asset_inventory",
                "sourceRoot": "assets",
                "totalFiles": 2,
                "records": records,
            }
        ),
        encoding="utf-8",
    )

    summary = module.seed_staging(
        manifest_path=manifest,
        output_root=repository / "output",
        repository_root=repository,
    )

    files = sorted((repository / "output/staging/count_13_14_a").iterdir())
    assert summary["copiedCount"] == 2
    assert len(files) == 2
    assert len({path.name for path in files}) == 2
