"""Project-wide pytest isolation.

Each invocation gets a fresh basetemp directory so a locked or partially
cleaned directory from an earlier Windows run cannot poison later runs.
All generated test artifacts remain below ``tmp/pytest_runs``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path


def pytest_configure(config) -> None:
    project_root = Path(__file__).resolve().parents[1]
    pytest_root = project_root / "tmp" / "pytest_runs"
    pytest_root.mkdir(parents=True, exist_ok=True)
    config.option.basetemp = tempfile.mkdtemp(prefix="pytest-", dir=pytest_root)
