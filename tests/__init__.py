"""Helpers for running Trinkle from a checkout."""

import os
from pathlib import Path


def source_env():
    """Expose the checkout to Python -S children that ignore editable installs."""
    return {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }
