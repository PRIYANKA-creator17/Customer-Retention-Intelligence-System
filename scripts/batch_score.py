#!/usr/bin/env python
"""Legacy batch scoring -- redirects to batch_inference."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestration.pipeline import run_batch_inference

if __name__ == "__main__":
    run_batch_inference()
