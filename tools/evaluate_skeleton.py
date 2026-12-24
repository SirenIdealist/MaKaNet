#!/usr/bin/env python3
"""Run the CPU evaluator from a checkout without importing the training stack."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    tools = Path(__file__).resolve().parents[1] / "makanet" / "tools"
    sys.path.insert(0, str(tools))
    runpy.run_path(str(tools / "evaluate_skeleton.py"), run_name="__main__")
