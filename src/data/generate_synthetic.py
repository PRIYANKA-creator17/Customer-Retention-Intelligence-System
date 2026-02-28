"""Generate realistic synthetic data for the retention intelligence system."""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import argparse

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Reproducibility
np.random.seed(42)

# --- Constants ---
N_CUSTOMERS = 2000
CHURN_RATE = 0.18
PLANS = ["free", "basic", "premium", "enterprise"]
PLAN_WEIGHTS = [0.15, 0.35, 0.30, 0.20]
PLAN_REVENUE = {"free": 0, "basic": 49, "premium": 149, "enterprise": 499}
INDUSTRIES = ["saas", "ecommerce", "fintech", "healthcare", "education", "media"]
REGIONS = ["US", "EU", "APAC", "LATAM"]
CHANNELS = ["survey", "support", "review", "social"]

FEEDBACK_TEMPLATES = {
    "positive": [
        "Great product, really helps our team stay organized.",
        "Love the new dashboard feature, very intuitive.",
        "Customer support was fast and helpful.",
        "The platform has improved our workflow significantly.",
        "Very satisfied with the enterprise plan features.",
        "Easy to integrate with our existing tools.",
        "The reporting capabilities are excellent.",
    ],
    "neutral": [
        "The product works fine for our basic needs.",
        "Some features are useful but others need work.",
        "It's okay, nothing special compared to competitors.",
        "Would be nice to have better mobile support.",
        "The tool does what it says, average experience.",
        "Decent platform but the UI could be modernized.",
    ],
    "negative_billing": [
        "We were charged twice this month, very frustrating.",
        "The pricing increase was not communicated well.",
        "Hidden fees in the enterprise plan, feeling deceived.",
        "Billing support is slow to resolve payment issues.",
        "The new pricing tier doesn't match the value provided.",
    ],
    "negative_product": [
        "The platform keeps crashing during peak hours.",
        "Key features are buggy and unreliable.",
        "API response times are unacceptably slow.",
        "Missing basic functionality that competitors offer.",
        "Data export feature is broken and hasn't been fixed for months.",
        "The latest update broke our integration.",
    ],
    "negative_support": [
        "Support takes days to respond to critical issues.",
        "Had to explain our problem to three different agents.",
        "Support tickets keep getting closed without resolution.",
        "No response to our escalation request for two weeks.",
        "The support team doesn't seem to understand our use case.",
    ],
    "negative_value": [
        "Not sure the ROI justifies the cost anymore.",
        "Considering switching to a cheaper alternative.",
        "We're not using half the features we're paying for.",
        "The competitor offers the same at half the price.",
        "Our team adoption is low, hard to justify renewal.",
    ],
}


def generate_customers(n: int = N_CUSTOMERS) -> pd.DataFrame:
    """Generate customer demographic/account records."""
    today = datetime.now()

    plans = np.random.choice(PLANS, size=n, p=PLAN_WEIGHTS)
    signup_dates = [
        today - timedelta(days=int(d))
        for d in np.random.exponential(scale=365, size=n).clip(30, 1200)
    ]

    customers = pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(n)],
        "signup_date": signup_dates,
        "plan_type": plans,
        "monthly_revenue": [PLAN_REVENUE[p] * np.random.uniform(0.8, 1.2) for p in plans],
        "industry": np.random.choice(INDUSTRIES, size=n),
        "company_size": np.random.choice(
            ["1-10", "11-50", "51-200", "201-1000", "1000+"], size=n,
            p=[0.20, 0.30, 0.25, 0.15, 0.10]
        ),
        "region": np.random.choice(REGIONS, size=n, p=[0.40, 0.30, 0.20, 0.10]),
    })

    # Assign churn labels with bias: free/basic plans churn more
    plan_churn_boost = {"free": 0.10, "basic": 0.03, "premium": -0.03, "enterprise": -0.06}
    churn_probs = np.array([
        np.clip(CHURN_RATE + plan_churn_boost[p], 0.08, 0.45) for p in plans
    ])
    customers["churned"] = np.random.binomial(1, churn_probs)

    # Randomly flip ~18% of labels to simulate real-world unpredictability
    flip_mask = np.random.random(n) < 0.18
    customers.loc[flip_mask, "churned"] = 1 - customers.loc[flip_mask, "churned"]

    logger.info(f"Generated {n} customers | churn rate: {customers['churned'].mean():.2%}")
    return customers


def generate_transactions(customers: pd.DataFrame, avg_events_per_customer: int = 80) -> pd.DataFrame:
    """Generate event/transaction logs per customer."""
    today = datetime.now()
    rows = []

    event_types = ["login", "feature_use", "support_ticket", "payment", "upgrade", "downgrade"]
    feature_names = ["dashboard", "reports", "integrations", "api", "exports", "settings", "analytics"]

    for _, cust in customers.iterrows():
        cid = cust["customer_id"]
        tenure = (today - cust["signup_date"]).days
        is_churned = cust["churned"] == 1

        # Nearly identical event volumes — signal comes from subtle distribution shifts
        churn_factor = np.random.uniform(0.65, 1.20) if is_churned else np.random.uniform(0.70, 1.20)
        n_events = int(np.random.poisson(avg_events_per_customer * churn_factor))
        n_events = max(5, n_events)

        for _ in range(n_events):
            days_ago = int(np.random.exponential(scale=39 if not is_churned else 41))
            days_ago = min(days_ago, tenure)
            ts = today - timedelta(days=days_ago, hours=np.random.randint(0, 24))

            # Minimal distribution differences — model must find weak signals
            if is_churned:
                evt_weights = [0.24, 0.21, 0.16, 0.15, 0.08, 0.16]
            else:
                evt_weights = [0.26, 0.23, 0.14, 0.15, 0.10, 0.12]

            event_type = np.random.choice(event_types, p=evt_weights)
            detail = None
            amount = None

            if event_type == "feature_use":
                detail = np.random.choice(feature_names)
            elif event_type == "payment":
                amount = cust["monthly_revenue"]
            elif event_type == "support_ticket":
                detail = np.random.choice(["bug_report", "billing_question", "feature_request", "complaint", "how_to"])

            rows.append({
                "transaction_id": f"TXN-{len(rows):07d}",
                "customer_id": cid,
                "timestamp": ts,
                "event_type": event_type,
                "event_detail": detail,
                "amount": amount,
            })

    txn = pd.DataFrame(rows)
    logger.info(f"Generated {len(txn)} transaction events")
    return txn


def generate_feedback(customers: pd.DataFrame, avg_feedbacks: float = 3.0) -> pd.DataFrame:
    """Generate customer feedback text data."""
    today = datetime.now()
    rows = []

    for _, cust in customers.iterrows():
        cid = cust["customer_id"]
        is_churned = cust["churned"] == 1
        tenure = (today - cust["signup_date"]).days

        n_fb = max(0, int(np.random.poisson(avg_feedbacks * (1.3 if is_churned else 1.0))))

        for _ in range(n_fb):
            days_ago = int(np.random.exponential(scale=45))
            days_ago = min(days_ago, tenure)
            ts = today - timedelta(days=days_ago)

            # Churned users skew negative but with realistic overlap
            if is_churned:
                category_weights = [0.10, 0.15, 0.22, 0.20, 0.18, 0.15]
            else:
                category_weights = [0.35, 0.25, 0.08, 0.12, 0.10, 0.10]

            categories = ["positive", "neutral", "negative_billing", "negative_product",
                         "negative_support", "negative_value"]
            category = np.random.choice(categories, p=category_weights)
            text = np.random.choice(FEEDBACK_TEMPLATES[category])

            # Assign rating consistent with sentiment
            if category == "positive":
                rating = np.random.choice([4, 5], p=[0.3, 0.7])
            elif category == "neutral":
                rating = np.random.choice([3, 4], p=[0.6, 0.4])
            else:
                rating = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])

            rows.append({
                "feedback_id": f"FB-{len(rows):06d}",
                "customer_id": cid,
                "timestamp": ts,
                "channel": np.random.choice(CHANNELS, p=[0.30, 0.35, 0.20, 0.15]),
                "text": text,
                "rating": int(rating),
            })

    fb = pd.DataFrame(rows)
    logger.info(f"Generated {len(fb)} feedback records")
    return fb


def main(output_dir: str = "data/raw"):
    """Generate and save all datasets."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    customers = generate_customers()
    transactions = generate_transactions(customers)
    feedback = generate_feedback(customers)

    customers.to_csv(out / "customers.csv", index=False)
    transactions.to_csv(out / "transactions.csv", index=False)
    feedback.to_csv(out / "customer_feedback.csv", index=False)

    logger.info(f"All datasets saved to {out}/")
    logger.info(f"  customers: {len(customers)} rows")
    logger.info(f"  transactions: {len(transactions)} rows")
    logger.info(f"  feedback: {len(feedback)} rows")

    return customers, transactions, feedback


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic retention data")
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()
    main(args.output_dir)
