"""docs/tools.md must match the tools' signatures and docstrings, and every tool must be documented."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_tool_reference_is_current():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "tool_reference.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_every_registered_tool_is_in_the_reference():
    pytest.importorskip("mcp")
    from autonator.server import app, core  # noqa: F401
    text = (ROOT / "docs" / "tools.md").read_text()
    missing = [name for name in list(core.TOOLS) + ["save_recipe", "remove_recipe"] if f"### `{name}`" not in text]
    assert not missing
