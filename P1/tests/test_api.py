"""Tests for API schemas, contracts, and endpoint structure.

Validates:
    - Pydantic schema construction
    - HealthResponse shape
    - Model metadata schema
    - Simulation request schema
"""

from datetime import datetime
from src.utils.schemas import (
    CustomerRecord,
    ChurnPrediction,
    RetentionRecommendation,
    PredictionRequest,
    HealthResponse,
    SimulationRequest,
    TrainingMetrics,
)


def test_customer_record_schema():
    record = CustomerRecord(
        customer_id="CUST-00001",
        signup_date=datetime(2024, 1, 15),
        plan_type="premium",
        monthly_revenue=149.0,
        region="US",
    )
    assert record.customer_id == "CUST-00001"
    assert record.plan_type == "premium"


def test_churn_prediction_schema():
    pred = ChurnPrediction(
        customer_id="CUST-00001",
        churn_probability=0.82,
        risk_tier="critical",
        top_risk_factors=[
            {"feature": "logins_7d", "shap_value": 0.15, "direction": "increases_churn"}
        ],
    )
    assert pred.churn_probability == 0.82
    assert pred.risk_tier == "critical"


def test_prediction_request():
    req = PredictionRequest(customer_id="CUST-00001")
    assert req.customer_id == "CUST-00001"


def test_health_response():
    resp = HealthResponse(
        status="ok",
        version="2.0.0",
        model_loaded=True,
        model_version="v2.0.0_20260301_120000",
        timestamp=datetime.now(),
    )
    assert resp.status == "ok"
    assert resp.model_version is not None


def test_simulation_request():
    req = SimulationRequest(budget_limit=50000.0)
    assert req.budget_limit == 50000.0

    req2 = SimulationRequest()
    assert req2.budget_limit is None


def test_training_metrics_schema():
    m = TrainingMetrics(
        roc_auc=0.85,
        pr_auc=0.72,
        brier_score=0.15,
        precision=0.70,
        recall=0.65,
        f1_score=0.67,
        recall_at_10pct=0.55,
        recall_at_20pct=0.72,
        optimal_threshold=0.42,
        n_train=1600,
        n_test=400,
        train_prevalence=0.18,
        test_prevalence=0.20,
        split_strategy="temporal",
    )
    assert m.roc_auc == 0.85
    assert m.split_strategy == "temporal"
