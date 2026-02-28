"""Tests for the recommendation engine.

Validates:
    - High-risk customers receive recommendations
    - Low-risk customers get low-cost actions only
    - All actions include human-readable reasons
    - Simulation mode returns valid structure
    - Revenue projection report structure
"""

from src.recommendations.engine import RetentionRecommender


def test_recommend_high_risk():
    recommender = RetentionRecommender()
    result = recommender.recommend(
        customer_id="CUST-00001",
        churn_probability=0.85,
        risk_tier="critical",
        monthly_revenue=149.0,
        tenure_days=200,
        churn_signals=["pricing_concern", "support_dissatisfaction"],
        sentiment="negative",
    )

    assert result["customer_id"] == "CUST-00001"
    assert result["risk_tier"] == "critical"
    assert len(result["recommended_actions"]) > 0
    assert result["estimated_ltv_at_risk"] > 0
    assert result["intervention_priority_score"] > 0.5


def test_recommend_low_risk():
    recommender = RetentionRecommender()
    result = recommender.recommend(
        customer_id="CUST-00099",
        churn_probability=0.10,
        risk_tier="low",
        monthly_revenue=49.0,
        tenure_days=400,
        churn_signals=[],
        sentiment="positive",
    )

    assert result["risk_tier"] == "low"
    for action in result["recommended_actions"]:
        assert action["cost"] <= 500


def test_reason_generation():
    recommender = RetentionRecommender()
    result = recommender.recommend(
        customer_id="CUST-00010",
        churn_probability=0.75,
        risk_tier="high",
        monthly_revenue=499.0,
        tenure_days=100,
        churn_signals=["product_frustration"],
        sentiment="negative",
    )

    for action in result["recommended_actions"]:
        assert "reason" in action
        assert len(action["reason"]) > 0


def test_simulation_returns_valid_structure():
    """Simulation must return budget, ROI, and customer coverage."""
    import pandas as pd

    recommender = RetentionRecommender()
    predictions = pd.DataFrame({
        "customer_id": ["C-1", "C-2", "C-3"],
        "churn_probability": [0.9, 0.6, 0.2],
        "risk_tier": ["critical", "high", "low"],
        "predicted_churn": [1, 1, 0],
    })
    features = pd.DataFrame({
        "customer_id": ["C-1", "C-2", "C-3"],
        "monthly_revenue": [499, 149, 49],
        "tenure_days": [100, 300, 500],
    })

    result = recommender.simulate(predictions, features, budget_limit=1000)

    assert "total_cost" in result
    assert "total_revenue_saved" in result
    assert "net_roi" in result
    assert "customers_covered" in result
    assert result["total_cost"] <= 1000


def test_revenue_projection_structure():
    """Revenue projection must include tier breakdown and ROI."""
    import pandas as pd

    recommender = RetentionRecommender()
    predictions = pd.DataFrame({
        "customer_id": ["C-1", "C-2"],
        "churn_probability": [0.85, 0.3],
        "risk_tier": ["critical", "low"],
        "predicted_churn": [1, 0],
    })
    features = pd.DataFrame({
        "customer_id": ["C-1", "C-2"],
        "monthly_revenue": [499, 49],
        "tenure_days": [100, 400],
    })

    recs = recommender.recommend_batch(predictions, features)
    report = recommender.generate_revenue_projection(recs, predictions, features)

    assert "tier_breakdown" in report
    assert "net_roi" in report
    assert "total_intervention_cost" in report
    assert "total_expected_recovery" in report
