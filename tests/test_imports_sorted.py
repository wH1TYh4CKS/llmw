import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("ruff") is None, reason="ruff is not installed")
def test_imports_are_sorted():
    result = subprocess.run(
        ["ruff", "check", "--isolated", "--target-version", "py310",
         "--no-cache", "--select", "I", "."],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout
