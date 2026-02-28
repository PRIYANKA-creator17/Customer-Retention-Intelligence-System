#!/usr/bin/env python
"""Dedicated training entrypoint.

Usage:
    python scripts/train.py                       # full pipeline (data gen + NLP)
    python scripts/train.py --skip-data-gen       # use existing CSVs
    python scripts/train.py --skip-nlp            # skip heavy NLP step
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestration.pipeline import run_training_pipeline


def main():
    parser = argparse.ArgumentParser(description="Train the churn model end-to-end")
    parser.add_argument("--skip-data-gen", action="store_true", help="Skip synthetic data generation")
    parser.add_argument("--skip-nlp", action="store_true", help="Skip NLP feedback analysis")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--models-dir", default="data/models")
    parser.add_argument("--outputs-dir", default="data/outputs")
    args = parser.parse_args()

    run_training_pipeline(
        skip_data_gen=args.skip_data_gen,
        skip_nlp=args.skip_nlp,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
    )


if __name__ == "__main__":
    main()
