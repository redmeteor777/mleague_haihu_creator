from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parent
PYTEST_RUNS_ROOT = REPOSITORY_ROOT / "tmp" / "pytest_runs"
PYTEST_RUN_ROOT = PYTEST_RUNS_ROOT / uuid.uuid4().hex
PYTEST_BASETEMP = PYTEST_RUN_ROOT / "basetemp"

# Keep every pytest-created temporary file inside tmp/, while ensuring that
# separate sandbox identities never have to reuse or delete each other's ACLs.
PYTEST_RUN_ROOT.mkdir(parents=True, exist_ok=False)
tempfile.tempdir = str(PYTEST_RUN_ROOT)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    config.option.basetemp = str(PYTEST_BASETEMP)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config: pytest.Config) -> None:
    shutil.rmtree(PYTEST_RUN_ROOT)
