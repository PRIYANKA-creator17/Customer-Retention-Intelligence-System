"""SHAP-based model explainability for churn predictions."""

import shap
import numpy as np
import pandas as pd
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ChurnExplainer:
    """Wraps SHAP TreeExplainer for churn model interpretation."""

    def __init__(self, model, feature_columns: list):
        self.model = model
        self.feature_columns = feature_columns
        self.explainer = shap.TreeExplainer(model)
        logger.info("SHAP TreeExplainer initialized")

    def explain_customer(self, features: pd.DataFrame, customer_id: str, top_n: int = 8) -> dict:
        """Get SHAP explanation for a single customer."""
        row = features[features["customer_id"] == customer_id]
        if row.empty:
            raise ValueError(f"Customer {customer_id} not found")

        X = row[self.feature_columns].values
        shap_values = self.explainer.shap_values(X)

        # For binary classification, take the positive class
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        else:
            sv = shap_values[0]

        # Build ranked factor list
        abs_sv = np.abs(sv)
        top_indices = abs_sv.argsort()[::-1][:top_n]

        factors = []
        for idx in top_indices:
            feat_name = self.feature_columns[idx]
            shap_val = float(sv[idx])
            feat_val = float(X[0][idx])

            factors.append({
                "feature": feat_name,
                "feature_value": feat_val,
                "shap_value": shap_val,
                "direction": "increases_churn" if shap_val > 0 else "decreases_churn",
                "impact": "high" if abs(shap_val) > np.percentile(abs_sv, 75) else "moderate",
            })

        return {
            "customer_id": customer_id,
            "base_value": float(self.explainer.expected_value[1] if isinstance(self.explainer.expected_value, list) else self.explainer.expected_value),
            "top_risk_factors": factors,
        }

    def explain_batch(self, features: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
        """Compute SHAP values for all customers."""
        X = features[self.feature_columns].values
        shap_values = self.explainer.shap_values(X)

        if isinstance(shap_values, list):
            sv = shap_values[1]
        else:
            sv = shap_values

        # Create DataFrame of SHAP values
        shap_df = pd.DataFrame(sv, columns=self.feature_columns)
        shap_df.insert(0, "customer_id", features["customer_id"].values)

        logger.info(f"Computed SHAP values for {len(features)} customers")
        return shap_df

    def get_global_importance(self, features: pd.DataFrame) -> pd.DataFrame:
        """Compute global feature importance via mean |SHAP|."""
        X = features[self.feature_columns].values
        shap_values = self.explainer.shap_values(X)

        if isinstance(shap_values, list):
            sv = shap_values[1]
        else:
            sv = shap_values

        importance = pd.DataFrame({
            "feature": self.feature_columns,
            "mean_abs_shap": np.abs(sv).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        return importance

    def generate_narrative(self, explanation: dict) -> str:
        """Generate human-readable explanation text."""
        factors = explanation["top_risk_factors"]
        increasing = [f for f in factors if f["direction"] == "increases_churn"]
        decreasing = [f for f in factors if f["direction"] == "decreases_churn"]

        lines = [f"Churn Risk Analysis for {explanation['customer_id']}:", ""]

        if increasing:
            lines.append("Key risk drivers:")
            for f in increasing[:5]:
                name = f["feature"].replace("_", " ").title()
                lines.append(f"  - {name} = {f['feature_value']:.1f} (risk impact: {f['impact']})")

        if decreasing:
            lines.append("\nProtective factors:")
            for f in decreasing[:3]:
                name = f["feature"].replace("_", " ").title()
                lines.append(f"  - {name} = {f['feature_value']:.1f} (protective impact: {f['impact']})")

        return "\n".join(lines)
