"""FastAPI application for Customer Retention Intelligence System.

This module is INFERENCE-ONLY.  It loads pre-computed artifacts produced by
the training pipeline (scripts/train.py).  No model training or feature
engineering happens here.

Endpoints:
    GET  /health                       — readiness probe
    POST /predict                      — single-customer prediction
    POST /predict/batch                — batch predictions
    GET  /customers/{id}/explain       — SHAP narrative
    GET  /customers/{id}/feedback      — feedback intelligence
    GET  /dashboard/summary            — aggregate KPIs
    GET  /features/importance          — global SHAP ranking
    POST /simulate                     — what-if budget simulation
    GET  /model/metrics                — training metrics JSON
"""

import json
import pickle
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from src.utils.schemas import (
    PredictionRequest, BatchPredictionRequest, PredictionResponse,
    HealthResponse, ChurnPrediction, RetentionRecommendation,
    SimulationRequest,
)
from src.models.churn_model import load_model, predict, get_feature_columns
from src.explainability.shap_explainer import ChurnExplainer
from src.recommendations.engine import RetentionRecommender
from src.utils.logger import get_logger, log_prediction

logger = get_logger(__name__)

# ---------- App state (populated at startup, read-only thereafter) ----------
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pre-computed artifacts on startup.  No training occurs."""
    logger.info("Loading model artifacts...")

    model, metadata = load_model("data/models")
    state["model"] = model
    state["metadata"] = metadata

    features = pd.read_csv("data/processed/features.csv")
    state["features"] = features
    state["explainer"] = ChurnExplainer(model, metadata["feature_columns"])
    state["recommender"] = RetentionRecommender()

    # Feedback intelligence (optional — system works without it)
    fb_intel_path = Path("data/outputs/feedback_intelligence.pkl")
    if fb_intel_path.exists():
        with open(fb_intel_path, "rb") as f:
            state["feedback_intel"] = pickle.load(f)
    else:
        state["feedback_intel"] = {}
        logger.warning("No feedback intelligence found — NLP features disabled")

    # Pre-compute predictions for fast serving
    predictions = predict(model, metadata, features)
    state["predictions"] = predictions

    # Load revenue projection if available
    rev_path = Path("data/outputs/revenue_projection_report.json")
    if rev_path.exists():
        with open(rev_path) as f:
            state["revenue_report"] = json.load(f)

    logger.info(f"API ready  |  model={metadata.get('version', 'unknown')}  |  customers={len(features)}")
    yield
    state.clear()


app = FastAPI(
    title="Customer Retention Intelligence API",
    version=settings["project"]["version"],
    description=(
        "Churn prediction, SHAP explainability, NLP feedback intelligence, "
        "ROI-aware retention recommendations, and what-if simulation."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings["api"]["cors_origins"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========================================================================== #
#  Health & metadata endpoints                                                #
# ========================================================================== #

@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    """Readiness probe for load-balancers and orchestrators."""
    return HealthResponse(
        status="ok",
        version=settings["project"]["version"],
        model_loaded="model" in state,
        model_version=state.get("metadata", {}).get("version"),
        timestamp=datetime.now(),
    )


@app.get("/model/metrics", tags=["ops"])
async def model_metrics():
    """Return training + holdout metrics for the loaded model."""
    metadata = state.get("metadata", {})
    return {
        "version": metadata.get("version"),
        "trained_at": metadata.get("trained_at"),
        "metrics": metadata.get("training_metrics", {}),
    }


# ========================================================================== #
#  Prediction endpoints                                                       #
# ========================================================================== #

@app.post("/predict", response_model=PredictionResponse, tags=["predict"])
async def predict_single(req: PredictionRequest):
    """Churn prediction + explanation + recommendation for one customer."""
    cid = req.customer_id
    predictions = state["predictions"]
    features = state["features"]

    pred_row = predictions[predictions["customer_id"] == cid]
    if pred_row.empty:
        raise HTTPException(404, f"Customer {cid} not found")

    pred = pred_row.iloc[0]

    # Explainability
    explanation = state["explainer"].explain_customer(features, cid)

    churn_pred = ChurnPrediction(
        customer_id=cid,
        churn_probability=float(pred["churn_probability"]),
        risk_tier=pred["risk_tier"],
        top_risk_factors=explanation["top_risk_factors"],
    )

    # Feedback intelligence
    fb_intel = state["feedback_intel"].get(cid)

    # Recommendations
    cust_feat = features[features["customer_id"] == cid].iloc[0]
    rec = state["recommender"].recommend(
        customer_id=cid,
        churn_probability=float(pred["churn_probability"]),
        risk_tier=pred["risk_tier"],
        monthly_revenue=float(cust_feat["monthly_revenue"]),
        tenure_days=int(cust_feat["tenure_days"]),
        churn_signals=fb_intel.get("churn_signals", []) if fb_intel else [],
        sentiment=fb_intel.get("sentiment", "neutral") if fb_intel else "neutral",
        top_risk_factors=explanation["top_risk_factors"],
    )

    # Audit log
    log_prediction(cid, float(pred["churn_probability"]), pred["risk_tier"])

    return PredictionResponse(
        customer_id=cid,
        churn_prediction=churn_pred,
        feedback_intelligence=fb_intel,
        recommendations=RetentionRecommendation(**rec),
        generated_at=datetime.now(),
    )


@app.post("/predict/batch", tags=["predict"])
async def predict_batch(req: BatchPredictionRequest):
    """Batch predictions for multiple or all customers."""
    predictions = state["predictions"]

    if req.customer_ids:
        filtered = predictions[predictions["customer_id"].isin(req.customer_ids)]
    else:
        filtered = predictions

    results = filtered.to_dict(orient="records")
    return {
        "count": len(results),
        "predictions": results,
        "generated_at": datetime.now().isoformat(),
    }


# ========================================================================== #
#  Explainability & feedback endpoints                                        #
# ========================================================================== #

@app.get("/customers/{customer_id}/explain", tags=["intelligence"])
async def explain_customer(customer_id: str):
    """SHAP explanation and human-readable narrative for a customer."""
    features = state["features"]
    try:
        explanation = state["explainer"].explain_customer(features, customer_id)
        narrative = state["explainer"].generate_narrative(explanation)
        explanation["narrative"] = narrative
        return explanation
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.get("/customers/{customer_id}/feedback", tags=["intelligence"])
async def customer_feedback(customer_id: str):
    """Feedback intelligence for a customer."""
    fb_intel = state["feedback_intel"].get(customer_id)
    if not fb_intel:
        raise HTTPException(404, f"No feedback intelligence for {customer_id}")
    return fb_intel


# ========================================================================== #
#  Dashboard aggregation endpoints                                            #
# ========================================================================== #

@app.get("/dashboard/summary", tags=["dashboard"])
async def dashboard_summary():
    """Aggregate KPIs for the executive dashboard."""
    predictions = state["predictions"]
    features = state["features"]
    metadata = state["metadata"]

    total = len(predictions)
    risk_dist = predictions["risk_tier"].value_counts().to_dict()
    avg_prob = float(predictions["churn_probability"].mean())
    at_risk = int((predictions["churn_probability"] >= 0.5).sum())

    total_revenue_at_risk = 0.0
    for _, row in predictions[predictions["churn_probability"] >= 0.4].iterrows():
        cust = features[features["customer_id"] == row["customer_id"]]
        if not cust.empty:
            total_revenue_at_risk += float(cust["monthly_revenue"].iloc[0]) * row["churn_probability"]

    test_metrics = metadata.get("training_metrics", {}).get("test_holdout", {})

    return {
        "total_customers": total,
        "risk_distribution": risk_dist,
        "average_churn_probability": round(avg_prob, 4),
        "customers_at_risk": at_risk,
        "monthly_revenue_at_risk": round(total_revenue_at_risk, 2),
        "model_version": metadata.get("version"),
        "model_metrics": {
            "roc_auc": test_metrics.get("roc_auc"),
            "pr_auc": test_metrics.get("pr_auc"),
            "recall_at_10pct": test_metrics.get("recall_at_10pct"),
            "f1_score": test_metrics.get("f1_score"),
        },
        "revenue_report": state.get("revenue_report"),
    }


@app.get("/features/importance", tags=["dashboard"])
async def feature_importance():
    """Global feature importance (mean |SHAP|)."""
    features = state["features"]
    importance = state["explainer"].get_global_importance(features)
    return importance.head(20).to_dict(orient="records")


# ========================================================================== #
#  Simulation endpoint                                                        #
# ========================================================================== #

@app.post("/simulate", tags=["simulation"])
async def simulate(req: SimulationRequest):
    """What-if analysis: given a budget, estimate churn reduction and ROI."""
    predictions = state["predictions"]
    features = state["features"]
    feedback_intel = state["feedback_intel"]

    result = state["recommender"].simulate(
        predictions=predictions,
        features=features,
        feedback_intel=feedback_intel,
        budget_limit=req.budget_limit,
    )

    # Strip per-customer details for API response (can be large)
    result.pop("simulation_details", None)
    return result
