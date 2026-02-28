"""Feature engineering: transform raw data into ML-ready features.

IMPORTANT: All time-relative computations use an explicit `reference_date`
parameter to guarantee reproducibility and prevent data leakage from
fluctuating datetime.now() calls.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_behavioral_features(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
    reference_date: datetime = None,
) -> pd.DataFrame:
    """Aggregate transaction logs into per-customer behavioral features.

    Args:
        customers: Customer account records.
        transactions: Event/transaction logs.
        reference_date: Fixed point-in-time for all relative calculations.
            Defaults to the max transaction timestamp (prevents future-leak).
    """
    if reference_date is None:
        reference_date = transactions["timestamp"].max()
        logger.info(f"Using inferred reference_date: {reference_date}")
    else:
        logger.info(f"Using explicit reference_date: {reference_date}")

    txn = transactions.copy()
    txn["days_ago"] = (reference_date - txn["timestamp"]).dt.days

    features = customers[["customer_id", "plan_type", "signup_date", "monthly_revenue", "churned"]].copy()

    # Tenure
    features["tenure_days"] = (reference_date - features["signup_date"]).dt.days

    # Plan encoding
    plan_map = {"free": 0, "basic": 1, "premium": 2, "enterprise": 3}
    features["plan_type_encoded"] = features["plan_type"].map(plan_map).fillna(0).astype(int)

    # --- Login features ---
    logins = txn[txn["event_type"] == "login"]

    for window in [7, 14, 30, 60, 90]:
        col = f"logins_{window}d"
        window_logins = logins[logins["days_ago"] <= window].groupby("customer_id").size().reset_index(name=col)
        features = features.merge(window_logins, on="customer_id", how="left")
        features[col] = features[col].fillna(0).astype(int)

    # Login trend: recent vs. older activity
    features["login_trend_7d_30d"] = np.where(
        features["logins_30d"] > 0,
        features["logins_7d"] / features["logins_30d"],
        0.0,
    )

    # --- Feature usage ---
    feat_use = txn[txn["event_type"] == "feature_use"]
    for window in [7, 30, 90]:
        col = f"feature_usage_{window}d"
        wu = feat_use[feat_use["days_ago"] <= window].groupby("customer_id").size().reset_index(name=col)
        features = features.merge(wu, on="customer_id", how="left")
        features[col] = features[col].fillna(0).astype(int)

    # Unique features used in 30d
    unique_feat = (
        feat_use[feat_use["days_ago"] <= 30]
        .groupby("customer_id")["event_detail"]
        .nunique()
        .reset_index(name="unique_features_30d")
    )
    features = features.merge(unique_feat, on="customer_id", how="left")
    features["unique_features_30d"] = features["unique_features_30d"].fillna(0).astype(int)

    # --- Support tickets ---
    support = txn[txn["event_type"] == "support_ticket"]
    for window in [7, 30, 90]:
        col = f"support_tickets_{window}d"
        st = support[support["days_ago"] <= window].groupby("customer_id").size().reset_index(name=col)
        features = features.merge(st, on="customer_id", how="left")
        features[col] = features[col].fillna(0).astype(int)

    # --- Recency features ---
    last_login = logins.groupby("customer_id")["days_ago"].min().reset_index(name="days_since_last_login")
    features = features.merge(last_login, on="customer_id", how="left")
    features["days_since_last_login"] = features["days_since_last_login"].fillna(features["tenure_days"])

    payments = txn[txn["event_type"] == "payment"]
    last_pay = payments.groupby("customer_id")["days_ago"].min().reset_index(name="days_since_last_payment")
    features = features.merge(last_pay, on="customer_id", how="left")
    features["days_since_last_payment"] = features["days_since_last_payment"].fillna(features["tenure_days"])

    # --- Downgrade / upgrade signals ---
    downgrades = txn[txn["event_type"] == "downgrade"].groupby("customer_id").size().reset_index(name="downgrade_count")
    features = features.merge(downgrades, on="customer_id", how="left")
    features["downgrade_count"] = features["downgrade_count"].fillna(0).astype(int)
    features["has_downgraded"] = (features["downgrade_count"] > 0).astype(int)

    upgrades = txn[txn["event_type"] == "upgrade"].groupby("customer_id").size().reset_index(name="upgrade_count")
    features = features.merge(upgrades, on="customer_id", how="left")
    features["upgrade_count"] = features["upgrade_count"].fillna(0).astype(int)

    # --- Revenue features ---
    features["revenue_per_tenure_month"] = np.where(
        features["tenure_days"] > 0,
        features["monthly_revenue"] * 12 / (features["tenure_days"] / 30),
        0,
    )

    # Drop intermediate columns
    features = features.drop(columns=["signup_date", "plan_type"], errors="ignore")

    logger.info(f"Engineered {len(features.columns) - 2} features for {len(features)} customers")
    return features


def add_feedback_features(
    features: pd.DataFrame,
    feedback: pd.DataFrame,
    reference_date: datetime = None,
) -> pd.DataFrame:
    """Add feedback-derived aggregate features.

    Args:
        features: Existing feature matrix.
        feedback: Raw feedback records.
        reference_date: Fixed point-in-time for relative calculations.
    """
    if reference_date is None:
        reference_date = feedback["timestamp"].max()

    fb = feedback.copy()
    fb["days_ago"] = (reference_date - fb["timestamp"]).dt.days

    # Feedback volume
    for window in [30, 90]:
        col = f"feedback_count_{window}d"
        fc = fb[fb["days_ago"] <= window].groupby("customer_id").size().reset_index(name=col)
        features = features.merge(fc, on="customer_id", how="left")
        features[col] = features[col].fillna(0).astype(int)

    # Average rating
    avg_rating = fb.groupby("customer_id")["rating"].mean().reset_index(name="avg_feedback_rating")
    features = features.merge(avg_rating, on="customer_id", how="left")
    features["avg_feedback_rating"] = features["avg_feedback_rating"].fillna(3.0)

    # Rating trend (last 30d vs all-time)
    recent_rating = (
        fb[fb["days_ago"] <= 30]
        .groupby("customer_id")["rating"]
        .mean()
        .reset_index(name="recent_avg_rating")
    )
    features = features.merge(recent_rating, on="customer_id", how="left")
    features["recent_avg_rating"] = features["recent_avg_rating"].fillna(features["avg_feedback_rating"])
    features["rating_trend"] = features["recent_avg_rating"] - features["avg_feedback_rating"]

    logger.info("Added feedback-derived features")
    return features


def build_feature_matrix(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
    feedback: pd.DataFrame,
    reference_date: datetime = None,
    save_path: str = None,
) -> pd.DataFrame:
    """Full feature engineering pipeline.

    Args:
        customers: Customer account records.
        transactions: Event/transaction logs.
        feedback: Feedback text records.
        reference_date: Fixed point-in-time (ensures reproducibility).
        save_path: Optional CSV output path.
    """
    features = compute_behavioral_features(customers, transactions, reference_date)
    features = add_feedback_features(features, feedback, reference_date)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(save_path, index=False)
        logger.info(f"Feature matrix saved to {save_path}")

    return features
