"""Pydantic schemas for data validation, API contracts, and output artifacts."""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ========================================================================== #
#  Raw Input Schemas                                                         #
# ========================================================================== #

class CustomerRecord(BaseModel):
    customer_id: str
    signup_date: datetime
    plan_type: str = Field(..., description="free | basic | premium | enterprise")
    monthly_revenue: float
    industry: Optional[str] = None
    company_size: Optional[str] = None
    region: str = "US"


class TransactionRecord(BaseModel):
    transaction_id: str
    customer_id: str
    timestamp: datetime
    event_type: str = Field(
        ..., description="login | feature_use | support_ticket | payment | upgrade | downgrade"
    )
    event_detail: Optional[str] = None
    amount: Optional[float] = None


class FeedbackRecord(BaseModel):
    feedback_id: str
    customer_id: str
    timestamp: datetime
    channel: str = Field(..., description="survey | support | review | social")
    text: str
    rating: Optional[int] = Field(None, ge=1, le=5)


# ========================================================================== #
#  Feature Schema                                                            #
# ========================================================================== #

class CustomerFeatures(BaseModel):
    customer_id: str
    tenure_days: int
    plan_type_encoded: int
    monthly_revenue: float
    total_logins_30d: int
    total_logins_7d: int
    login_trend: float
    feature_usage_30d: int
    support_tickets_30d: int
    support_tickets_90d: int
    days_since_last_login: int
    days_since_last_payment: int
    payment_failures_90d: int
    avg_session_duration: Optional[float] = None
    nps_score: Optional[float] = None
    sentiment_score: Optional[float] = None
    feedback_count_90d: int = 0
    has_downgraded: bool = False
    churned: Optional[bool] = None


# ========================================================================== #
#  Model Output Schemas                                                      #
# ========================================================================== #

class RiskFactor(BaseModel):
    feature: str
    feature_value: float
    shap_value: float
    direction: str = Field(..., description="increases_churn | decreases_churn")
    impact: str = Field(..., description="high | moderate")


class ChurnPrediction(BaseModel):
    customer_id: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    risk_tier: str = Field(..., description="critical | high | medium | low")
    top_risk_factors: list[dict] = Field(
        ..., description="List of {feature, shap_value, direction} dicts"
    )


class FeedbackIntelligenceSchema(BaseModel):
    customer_id: str
    dominant_topic: str
    topic_confidence: float
    sentiment: str
    sentiment_score: float
    evidence_snippets: list[str]
    churn_signals: list[str]


class ScoredAction(BaseModel):
    action_id: str
    action_name: str
    relevance_score: float
    expected_retention_lift: float
    cost: float
    expected_recovery: float
    roi: float
    composite_score: float
    within_budget: bool
    reason: str = ""


class RetentionRecommendation(BaseModel):
    customer_id: str
    churn_probability: float
    risk_tier: str
    recommended_actions: list[dict] = Field(
        ..., description="Ordered list of scored retention actions"
    )
    estimated_ltv_at_risk: float
    intervention_priority_score: float


# ========================================================================== #
#  Metrics Schemas                                                           #
# ========================================================================== #

class TrainingMetrics(BaseModel):
    """Comprehensive model evaluation metrics."""
    roc_auc: float
    pr_auc: float
    brier_score: float
    precision: float
    recall: float
    f1_score: float
    recall_at_10pct: float
    recall_at_20pct: float
    optimal_threshold: float
    n_train: int
    n_test: int
    train_prevalence: float
    test_prevalence: float
    split_strategy: str


class ModelMetadata(BaseModel):
    """Versioned model metadata persisted as JSON."""
    version: str
    trained_at: str
    feature_columns: list[str]
    optimal_threshold: float
    training_metrics: dict
    config_snapshot: dict
    n_samples: int
    churn_rate: float


# ========================================================================== #
#  Simulation Schemas                                                        #
# ========================================================================== #

class SimulationRequest(BaseModel):
    budget_limit: Optional[float] = None
    target_churn_reduction: Optional[float] = None


class SimulationResult(BaseModel):
    budget_used: float
    total_cost: float
    total_revenue_saved: float
    net_roi: float
    customers_covered: int
    customers_total: int
    estimated_churn_reduction: float


class RevenueProjection(BaseModel):
    generated_at: str
    total_customers: int
    customers_at_risk: int
    annual_revenue: float
    monthly_revenue_at_risk: float
    total_intervention_cost: float
    total_expected_recovery: float
    net_roi: float
    tier_breakdown: dict


# ========================================================================== #
#  API Request / Response Schemas                                            #
# ========================================================================== #

class PredictionRequest(BaseModel):
    customer_id: str


class BatchPredictionRequest(BaseModel):
    customer_ids: list[str] = Field(default=None, description="None = all customers")


class PredictionResponse(BaseModel):
    customer_id: str
    churn_prediction: ChurnPrediction
    feedback_intelligence: Optional[FeedbackIntelligenceSchema] = None
    recommendations: RetentionRecommendation
    generated_at: datetime


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    model_version: Optional[str] = None
    timestamp: datetime
