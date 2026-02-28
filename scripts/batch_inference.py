#!/usr/bin/env python
"""Batch inference entrypoint: score all customers with a pre-trained model.

No training happens here. This is what runs on a schedule in production.

Usage:
    python scripts/batch_inference.py
    python scripts/batch_inference.py --features data/processed/features.csv
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestration.pipeline import run_batch_inference


def main():
    parser = argparse.ArgumentParser(description="Batch-score customers (no training)")
    parser.add_argument("--features", default="data/processed/features.csv", help="Feature matrix CSV")
    parser.add_argument("--models-dir", default="data/models")
    parser.add_argument("--outputs-dir", default="data/outputs")
    args = parser.parse_args()

    run_batch_inference(
        features_path=args.features,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
    )


if __name__ == "__main__":
    main()
