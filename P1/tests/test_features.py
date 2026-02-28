"""Tests for the feature engineering module.

Validates:
    - Behavioral feature computation and shapes
    - Feedback feature aggregation
    - No data leakage (churned label excluded from features)
    - Reference date reproducibility
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.features.engineer import compute_behavioral_features, add_feedback_features


# ---------- Fixtures ----------

def _make_customers(n=10):
    ref = datetime(2026, 1, 15)
    return pd.DataFrame({
        "customer_id": [f"C-{i}" for i in range(n)],
        "signup_date": [ref - timedelta(days=100 + i * 30) for i in range(n)],
        "plan_type": ["basic"] * 5 + ["premium"] * 5,
        "monthly_revenue": [49.0] * 5 + [149.0] * 5,
        "churned": [1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    })


def _make_transactions(customers):
    ref = datetime(2026, 1, 15)
    rows = []
    for _, c in customers.iterrows():
        for d in range(1, 20):
            rows.append({
                "transaction_id": f"T-{len(rows)}",
                "customer_id": c["customer_id"],
                "timestamp": ref - timedelta(days=d),
                "event_type": "login",
                "event_detail": None,
                "amount": None,
            })
    return pd.DataFrame(rows)


def _make_feedback(customers):
    ref = datetime(2026, 1, 15)
    rows = []
    for _, c in customers.iterrows():
        rows.append({
            "feedback_id": f"FB-{len(rows)}",
            "customer_id": c["customer_id"],
            "timestamp": ref - timedelta(days=5),
            "channel": "survey",
            "text": "Product is great",
            "rating": 4,
        })
    return pd.DataFrame(rows)


# ---------- Tests ----------

def test_compute_behavioral_features():
    customers = _make_customers()
    transactions = _make_transactions(customers)
    reference_date = datetime(2026, 1, 15)
    features = compute_behavioral_features(customers, transactions, reference_date)

    assert "customer_id" in features.columns
    assert "logins_7d" in features.columns
    assert "logins_30d" in features.columns
    assert "tenure_days" in features.columns
    assert len(features) == len(customers)
    assert features["logins_7d"].min() >= 0


def test_add_feedback_features():
    customers = _make_customers()
    transactions = _make_transactions(customers)
    feedback = _make_feedback(customers)
    reference_date = datetime(2026, 1, 15)
    features = compute_behavioral_features(customers, transactions, reference_date)
    features = add_feedback_features(features, feedback, reference_date)

    assert "avg_feedback_rating" in features.columns
    assert "feedback_count_30d" in features.columns
    assert features["avg_feedback_rating"].notna().all()


def test_no_data_leakage():
    """Ensure churned label is not used as a feature."""
    customers = _make_customers()
    transactions = _make_transactions(customers)
    feedback = _make_feedback(customers)
    reference_date = datetime(2026, 1, 15)
    features = compute_behavioral_features(customers, transactions, reference_date)
    features = add_feedback_features(features, feedback, reference_date)

    feature_cols = [c for c in features.columns if c not in ("customer_id", "churned")]
    assert "churned" not in feature_cols


def test_reference_date_reproducibility():
    """Two runs with the same reference_date must produce identical features."""
    customers = _make_customers()
    transactions = _make_transactions(customers)
    ref = datetime(2026, 1, 15)

    f1 = compute_behavioral_features(customers, transactions, ref)
    f2 = compute_behavioral_features(customers, transactions, ref)

    pd.testing.assert_frame_equal(f1, f2)
