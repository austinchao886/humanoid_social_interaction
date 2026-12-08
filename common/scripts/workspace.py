"""Locate the workspace root from any module."""

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
