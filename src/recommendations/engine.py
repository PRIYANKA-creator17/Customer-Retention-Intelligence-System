"""Recommendation engine: match at-risk customers with ROI-optimized retention actions.

Production additions over v1:
    - Global monthly budget enforcement
    - Simulation / what-if analysis mode
    - Revenue projection report generation
    - Global revenue-saved metric
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RetentionRecommender:
    """Generates prioritized, explainable retention recommendations."""

    def __init__(self):
        cfg = settings["recommendations"]
        self.actions = cfg["actions"]
        self.avg_ltv = cfg["avg_customer_ltv"]
        self.cost_ratio = cfg["retention_cost_ratio"]
        self.risk_tiers = cfg["risk_tiers"]
        self.global_budget = cfg.get("global_monthly_budget", float("inf"))
        self.prioritize_by = cfg.get("prioritize_by", "intervention_priority_score")

    # ------------------------------------------------------------------
    # Core scoring logic
    # ------------------------------------------------------------------

    def _estimate_ltv_at_risk(self, monthly_revenue: float, churn_prob: float, tenure_days: int) -> float:
        """Estimate customer lifetime value at risk."""
        remaining_months = max(1, 24 - (tenure_days / 30))
        projected_ltv = monthly_revenue * remaining_months
        return projected_ltv * churn_prob

    def _score_action(self, action: dict, customer_context: dict) -> dict:
        """Score a retention action for a specific customer."""
        churn_prob = customer_context["churn_probability"]
        ltv_at_risk = customer_context["ltv_at_risk"]
        churn_signals = customer_context.get("churn_signals", [])
        sentiment = customer_context.get("sentiment", "neutral")

        # Base relevance from segment matching
        relevance = 0.0

        signal_action_map = {
            "pricing_concern": ["loyalty_reward", "billing_adjustment"],
            "competitor_mention": ["account_review", "loyalty_reward", "feature_preview"],
            "product_frustration": ["product_training", "support_escalation", "feature_preview"],
            "support_dissatisfaction": ["support_escalation", "personalized_outreach"],
            "low_value_perception": ["account_review", "product_training", "feature_preview"],
        }

        for signal in churn_signals:
            if action["id"] in signal_action_map.get(signal, []):
                relevance += 0.3

        # Risk tier boost
        if churn_prob >= self.risk_tiers["critical"]:
            relevance += 0.3
        elif churn_prob >= self.risk_tiers["high"]:
            relevance += 0.2

        # Negative sentiment boost for outreach-type actions
        if sentiment == "negative" and action["id"] in ["personalized_outreach", "account_review"]:
            relevance += 0.2

        # ROI calculation: Expected ROI = (Retention Lift x LTV) - Cost
        expected_recovery = ltv_at_risk * action["expected_retention_lift"]
        roi = (expected_recovery - action["cost"]) / max(action["cost"], 1)

        # Budget constraint
        max_spend = max(ltv_at_risk * self.cost_ratio, 100 if churn_prob >= self.risk_tiers["high"] else 0)
        within_budget = action["cost"] <= max_spend or churn_prob >= self.risk_tiers["critical"]

        if within_budget:
            if roi > 0:
                score = relevance * roi
            elif churn_prob >= self.risk_tiers["high"] and relevance > 0:
                score = relevance * 0.1
            else:
                score = 0.0
        else:
            score = 0.0

        return {
            "action_id": action["id"],
            "action_name": action["name"],
            "relevance_score": round(relevance, 3),
            "expected_retention_lift": action["expected_retention_lift"],
            "cost": action["cost"],
            "expected_recovery": round(expected_recovery, 2),
            "roi": round(roi, 2),
            "composite_score": round(score, 3),
            "within_budget": within_budget,
        }

    def _generate_reason(self, action_id: str, customer_context: dict) -> str:
        """Generate human-readable reason for recommending an action."""
        churn_signals = customer_context.get("churn_signals", [])
        risk_tier = customer_context.get("risk_tier", "medium")
        top_factors = customer_context.get("top_risk_factors", [])

        reason_parts = []
        signal_reasons = {
            "pricing_concern": "Customer has expressed pricing concerns",
            "competitor_mention": "Customer has mentioned competitors or switching",
            "product_frustration": "Customer reports product quality issues",
            "support_dissatisfaction": "Customer is dissatisfied with support experience",
            "low_value_perception": "Customer questions the value of the product",
        }
        for signal in churn_signals:
            if signal in signal_reasons:
                reason_parts.append(signal_reasons[signal])

        if top_factors:
            top = top_factors[0]
            feat = top["feature"].replace("_", " ")
            if top["direction"] == "increases_churn":
                reason_parts.append(f"High churn risk driven by {feat}")

        if not reason_parts:
            reason_parts.append(f"Customer is in {risk_tier} risk tier")

        return ". ".join(reason_parts[:2]) + "."

    # ------------------------------------------------------------------
    # Single customer recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        customer_id: str,
        churn_probability: float,
        risk_tier: str,
        monthly_revenue: float,
        tenure_days: int,
        top_risk_factors: list = None,
        churn_signals: list = None,
        sentiment: str = "neutral",
        max_actions: int = 5,
    ) -> dict:
        """Generate ranked retention recommendations for a customer."""
        ltv_at_risk = self._estimate_ltv_at_risk(monthly_revenue, churn_probability, tenure_days)

        customer_context = {
            "customer_id": customer_id,
            "churn_probability": churn_probability,
            "risk_tier": risk_tier,
            "ltv_at_risk": ltv_at_risk,
            "churn_signals": churn_signals or [],
            "sentiment": sentiment,
            "top_risk_factors": top_risk_factors or [],
        }

        scored_actions = [self._score_action(a, customer_context) for a in self.actions]
        viable = [a for a in scored_actions if a["composite_score"] > 0]
        viable.sort(key=lambda x: x["composite_score"], reverse=True)
        top_actions = viable[:max_actions]

        for action in top_actions:
            action["reason"] = self._generate_reason(action["action_id"], customer_context)

        priority = churn_probability * 0.6 + min(ltv_at_risk / self.avg_ltv, 1.0) * 0.4

        return {
            "customer_id": customer_id,
            "churn_probability": round(churn_probability, 4),
            "risk_tier": risk_tier,
            "recommended_actions": top_actions,
            "estimated_ltv_at_risk": round(ltv_at_risk, 2),
            "intervention_priority_score": round(priority, 4),
        }

    # ------------------------------------------------------------------
    # Batch recommendation with global budget enforcement
    # ------------------------------------------------------------------

    def recommend_batch(
        self,
        predictions: pd.DataFrame,
        features: pd.DataFrame,
        feedback_intel: dict = None,
    ) -> list[dict]:
        """Generate recommendations for all customers, respecting global budget."""
        raw_results = []

        for _, row in predictions.iterrows():
            cid = row["customer_id"]
            cust_feat = features[features["customer_id"] == cid]

            monthly_rev = float(cust_feat["monthly_revenue"].iloc[0]) if not cust_feat.empty else 100
            tenure = int(cust_feat["tenure_days"].iloc[0]) if not cust_feat.empty else 180

            signals = []
            sentiment = "neutral"
            if feedback_intel and cid in feedback_intel:
                fi = feedback_intel[cid]
                signals = fi.get("churn_signals", [])
                sentiment = fi.get("sentiment", "neutral")

            rec = self.recommend(
                customer_id=cid,
                churn_probability=row["churn_probability"],
                risk_tier=row["risk_tier"],
                monthly_revenue=monthly_rev,
                tenure_days=tenure,
                churn_signals=signals,
                sentiment=sentiment,
            )
            raw_results.append(rec)

        # --- Global budget enforcement ---
        raw_results.sort(key=lambda x: x["intervention_priority_score"], reverse=True)
        budget_remaining = self.global_budget
        for rec in raw_results:
            kept_actions = []
            for action in rec["recommended_actions"]:
                if action["cost"] <= budget_remaining:
                    budget_remaining -= action["cost"]
                    kept_actions.append(action)
            rec["recommended_actions"] = kept_actions

        logger.info(
            f"Generated recommendations for {len(raw_results)} customers "
            f"| Budget used: ${self.global_budget - budget_remaining:,.0f}/{self.global_budget:,.0f}"
        )
        return raw_results

    # ------------------------------------------------------------------
    # Simulation / what-if analysis
    # ------------------------------------------------------------------

    def simulate(
        self,
        predictions: pd.DataFrame,
        features: pd.DataFrame,
        feedback_intel: dict = None,
        budget_limit: float = None,
    ) -> dict:
        """What-if simulation: given a budget, estimate churn reduction and ROI.

        This allocates the *best single action* per customer in priority order
        until the budget is exhausted, then reports aggregate impact.
        """
        if budget_limit is None:
            budget_limit = self.global_budget

        # Generate unconstrained recommendations
        all_recs = []
        for _, row in predictions.iterrows():
            cid = row["customer_id"]
            cust_feat = features[features["customer_id"] == cid]
            monthly_rev = float(cust_feat["monthly_revenue"].iloc[0]) if not cust_feat.empty else 100
            tenure = int(cust_feat["tenure_days"].iloc[0]) if not cust_feat.empty else 180

            signals, sentiment = [], "neutral"
            if feedback_intel and cid in feedback_intel:
                fi = feedback_intel[cid]
                signals = fi.get("churn_signals", [])
                sentiment = fi.get("sentiment", "neutral")

            rec = self.recommend(
                customer_id=cid,
                churn_probability=row["churn_probability"],
                risk_tier=row["risk_tier"],
                monthly_revenue=monthly_rev,
                tenure_days=tenure,
                churn_signals=signals,
                sentiment=sentiment,
            )
            all_recs.append(rec)

        # Sort by priority
        all_recs.sort(key=lambda x: x["intervention_priority_score"], reverse=True)

        total_cost = 0.0
        total_recovery = 0.0
        covered = 0
        details = []

        for rec in all_recs:
            if not rec["recommended_actions"]:
                continue
            best = rec["recommended_actions"][0]
            if total_cost + best["cost"] > budget_limit:
                continue

            total_cost += best["cost"]
            total_recovery += best["expected_recovery"]
            covered += 1
            details.append({
                "customer_id": rec["customer_id"],
                "action": best["action_name"],
                "cost": best["cost"],
                "expected_recovery": best["expected_recovery"],
                "cumulative_cost": round(total_cost, 2),
                "cumulative_recovery": round(total_recovery, 2),
            })

        predicted_churners = int(predictions["predicted_churn"].sum()) if "predicted_churn" in predictions.columns else int((predictions["churn_probability"] >= 0.5).sum())
        estimated_reduction = covered / max(predicted_churners, 1)

        return {
            "budget_limit": budget_limit,
            "total_cost": round(total_cost, 2),
            "total_revenue_saved": round(total_recovery, 2),
            "net_roi": round((total_recovery - total_cost) / max(total_cost, 1), 2),
            "customers_covered": covered,
            "customers_total": len(predictions),
            "estimated_churn_reduction": round(estimated_reduction, 4),
            "simulation_details": details,
        }

    # ------------------------------------------------------------------
    # Revenue projection report
    # ------------------------------------------------------------------

    def generate_revenue_projection(
        self,
        recommendations: list[dict],
        predictions: pd.DataFrame,
        features: pd.DataFrame,
    ) -> dict:
        """Build a comprehensive revenue projection report.

        Output is saved as `revenue_projection_report.json`.
        """
        total_customers = len(predictions)
        at_risk = predictions[predictions["churn_probability"] >= 0.4]

        total_annual_revenue = float(features["monthly_revenue"].sum()) * 12
        monthly_revenue_at_risk = 0.0
        for _, row in at_risk.iterrows():
            cust = features[features["customer_id"] == row["customer_id"]]
            if not cust.empty:
                monthly_revenue_at_risk += float(cust["monthly_revenue"].iloc[0]) * row["churn_probability"]

        total_cost = 0.0
        total_recovery = 0.0
        tier_breakdown = {}

        for tier in ["critical", "high", "medium", "low"]:
            tier_recs = [r for r in recommendations if r["risk_tier"] == tier]
            tier_cost = sum(
                a["cost"]
                for r in tier_recs
                for a in r.get("recommended_actions", [])
            )
            tier_recovery = sum(
                a["expected_recovery"]
                for r in tier_recs
                for a in r.get("recommended_actions", [])
            )
            tier_count = len(tier_recs)

            tier_breakdown[tier] = {
                "count": tier_count,
                "intervention_cost": round(tier_cost, 2),
                "expected_recovery": round(tier_recovery, 2),
                "net_value": round(tier_recovery - tier_cost, 2),
            }
            total_cost += tier_cost
            total_recovery += tier_recovery

        report = {
            "generated_at": datetime.now().isoformat(),
            "total_customers": total_customers,
            "customers_at_risk": len(at_risk),
            "annual_revenue": round(total_annual_revenue, 2),
            "monthly_revenue_at_risk": round(monthly_revenue_at_risk, 2),
            "total_intervention_cost": round(total_cost, 2),
            "total_expected_recovery": round(total_recovery, 2),
            "net_roi": round((total_recovery - total_cost) / max(total_cost, 1), 2),
            "tier_breakdown": tier_breakdown,
        }

        logger.info(
            f"Revenue projection: cost=${total_cost:,.0f} -> "
            f"recovery=${total_recovery:,.0f} (ROI={report['net_roi']:.1f}x)"
        )
        return report
