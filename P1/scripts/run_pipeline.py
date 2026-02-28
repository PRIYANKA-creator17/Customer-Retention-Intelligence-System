#!/usr/bin/env python
"""Convenience wrapper -- delegates to the training pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestration.pipeline import run_training_pipeline

if __name__ == "__main__":
    run_training_pipeline()
