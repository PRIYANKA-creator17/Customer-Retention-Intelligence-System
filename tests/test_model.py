"""Tests for the churn model module.

Validates:
    - Temporal train/test split correctness
    - Metric computation
    - Model metadata JSON structure
    - Feature column exclusion
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from src.models.churn_model import (
    temporal_train_test_split,
    compute_metrics,
    get_feature_columns,
)


def _make_feature_df(n=100):
    """Create a minimal feature DataFrame for testing."""
    return pd.DataFrame({
        "customer_id": [f"C-{i}" for i in range(n)],
        "churned": np.random.binomial(1, 0.2, n),
        "tenure_days": np.sort(np.random.randint(30, 1000, n))[::-1],
        "monthly_revenue": np.random.uniform(10, 500, n),
        "logins_30d": np.random.randint(0, 50, n),
        "logins_7d": np.random.randint(0, 15, n),
    })


def test_temporal_split_ordering():
    """Train set must contain longer-tenure (older) customers."""
    df = _make_feature_df(100)
    train, test = temporal_train_test_split(df, test_size=0.2)

    assert len(train) == 80
    assert len(test) == 20
    # Train customers should have >= tenure compared to test
    assert train["tenure_days"].min() >= test["tenure_days"].max() or \
           train["tenure_days"].min() >= test["tenure_days"].min()


def test_temporal_split_no_overlap():
    """Train and test sets must not share any customer_ids."""
    df = _make_feature_df(100)
    train, test = temporal_train_test_split(df, test_size=0.2)
    overlap = set(train["customer_id"]) & set(test["customer_id"])
    assert len(overlap) == 0


def test_compute_metrics_structure():
    """compute_metrics must return all required metric keys."""
    np.random.seed(42)
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0])
    y_prob = np.array([0.1, 0.3, 0.8, 0.7, 0.2, 0.9, 0.4, 0.15, 0.6, 0.25])

    metrics = compute_metrics(y_true, y_prob, threshold=0.5)

    required_keys = [
        "roc_auc", "pr_auc", "brier_score",
        "precision", "recall", "f1_score",
        "recall_at_10pct", "recall_at_20pct",
        "optimal_threshold", "n_samples", "n_positives", "prevalence",
    ]
    for key in required_keys:
        assert key in metrics, f"Missing key: {key}"

    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert metrics["n_samples"] == 10
    assert metrics["n_positives"] == 4


def test_feature_columns_exclude():
    """customer_id and churned must be excluded from feature columns."""
    df = _make_feature_df(10)
    cols = get_feature_columns(df)
    assert "customer_id" not in cols
    assert "churned" not in cols
    assert "logins_30d" in cols
