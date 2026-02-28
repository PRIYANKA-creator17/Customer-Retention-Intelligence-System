"""Data ingestion: load, validate, and merge raw data sources."""

import pandas as pd
from pathlib import Path
from typing import Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_customers(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["signup_date"])
    logger.info(f"Loaded {len(df)} customer records from {path}")
    return df


def load_transactions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    logger.info(f"Loaded {len(df)} transactions from {path}")
    return df


def load_feedback(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    logger.info(f"Loaded {len(df)} feedback records from {path}")
    return df


def validate_data(customers: pd.DataFrame, transactions: pd.DataFrame, feedback: pd.DataFrame):
    """Basic data quality checks."""
    # Check required columns
    assert "customer_id" in customers.columns, "customers missing customer_id"
    assert "customer_id" in transactions.columns, "transactions missing customer_id"
    assert "customer_id" in feedback.columns, "feedback missing customer_id"

    # Check for orphan transaction/feedback records
    valid_ids = set(customers["customer_id"])
    txn_orphans = set(transactions["customer_id"]) - valid_ids
    fb_orphans = set(feedback["customer_id"]) - valid_ids

    if txn_orphans:
        logger.warning(f"{len(txn_orphans)} orphan customer_ids in transactions")
    if fb_orphans:
        logger.warning(f"{len(fb_orphans)} orphan customer_ids in feedback")

    logger.info("Data validation passed")


def ingest_all(raw_dir: str = "data/raw") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate all raw data."""
    raw = Path(raw_dir)
    customers = load_customers(raw / "customers.csv")
    transactions = load_transactions(raw / "transactions.csv")
    feedback = load_feedback(raw / "customer_feedback.csv")
    validate_data(customers, transactions, feedback)
    return customers, transactions, feedback
