#!/usr/bin/env python3
"""Run the public WorldGround3D inference CLI from a training checkout."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.infer_worldground3d import main

if __name__ == "__main__":
    main()
