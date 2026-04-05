"""Ensure the real warp-lang package is importable, not the repo's warp/ dir."""

import sys
from pathlib import Path

# Remove the parent repo's directory from sys.path if present,
# to avoid importing the local warp/ source instead of warp-lang.
repo_root = str(Path(__file__).resolve().parent.parent)
while repo_root in sys.path:
    sys.path.remove(repo_root)
