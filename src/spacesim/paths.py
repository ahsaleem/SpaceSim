"""Bundled data locations, resolved from the package so the cwd does not matter."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/spacesim/paths.py -> checkout root
SCENARIO_DIR = REPO_ROOT / "scenarios"
TEXTURE_DIR = REPO_ROOT / "assets" / "textures"
