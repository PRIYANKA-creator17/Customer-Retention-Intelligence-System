#!/usr/bin/env python
"""Generate static output visualizations for README / portfolio showcase."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = Path("docs/screenshots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Style
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.family": "sans-serif",
    "font.size": 11,
})

COLORS = {
    "critical": "#e74c3c",
    "high": "#e67e22",
    "medium": "#f1c40f",
    "low": "#2ecc71",
    "primary": "#3498db",
    "secondary": "#9b59b6",
    "dark": "#2c3e50",
}


def plot_risk_distribution(predictions: pd.DataFrame):
    """Risk tier distribution bar chart."""
    fig, ax = plt.subplots(figsize=(8, 5))
    tier_order = ["critical", "high", "medium", "low"]
    counts = predictions["risk_tier"].value_counts()

    bars = ax.bar(
        tier_order,
        [counts.get(t, 0) for t in tier_order],
        color=[COLORS[t] for t in tier_order],
        edgecolor="white",
        linewidth=1.5,
    )

    for bar, tier in zip(bars, tier_order):
        count = counts.get(tier, 0)
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
                str(count), ha="center", va="bottom", fontweight="bold", fontsize=13)

    ax.set_title("Customer Risk Distribution", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Risk Tier", fontsize=12)
    ax.set_ylabel("Number of Customers", fontsize=12)
    ax.set_ylim(0, max(counts.values) * 1.15)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "risk_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: risk_distribution.png")


def plot_churn_probability_histogram(predictions: pd.DataFrame):
    """Churn probability distribution."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(predictions["churn_probability"], bins=40, color=COLORS["primary"],
            edgecolor="white", linewidth=0.5, alpha=0.85)

    ax.axvline(x=0.5, color=COLORS["critical"], linestyle="--", linewidth=2, label="Decision threshold (0.5)")
    ax.legend(fontsize=11)

    ax.set_title("Churn Probability Distribution", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Churn Probability", fontsize=12)
    ax.set_ylabel("Number of Customers", fontsize=12)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "churn_probability_dist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: churn_probability_dist.png")


def plot_feature_importance(importance: pd.DataFrame):
    """Top features by SHAP importance."""
    top = importance.head(12).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.barh(
        top["feature"].str.replace("_", " ").str.title(),
        top["mean_abs_shap"],
        color=COLORS["primary"],
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_title("Global Feature Importance (Mean |SHAP|)", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=12)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: feature_importance.png")


def plot_customer_deep_dive(predictions: pd.DataFrame, recommendations: list):
    """Single customer analysis card."""
    # Pick a high-risk paying customer with recommendations
    high_risk = predictions[predictions["risk_tier"] == "critical"]
    recs_by_id = {r["customer_id"]: r for r in recommendations}

    sample_cid = None
    for cid in high_risk["customer_id"]:
        r = recs_by_id.get(cid, {})
        if len(r.get("recommended_actions", [])) >= 2 and r.get("estimated_ltv_at_risk", 0) > 200:
            sample_cid = cid
            break

    if not sample_cid:
        sample_cid = high_risk["customer_id"].iloc[0]

    pred = predictions[predictions["customer_id"] == sample_cid].iloc[0]
    rec = recs_by_id.get(sample_cid, {})

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.2]})

    # Left: Churn risk gauge
    ax_gauge = axes[0]
    prob = pred["churn_probability"]
    tier = pred["risk_tier"]

    theta = np.linspace(0, np.pi, 100)
    ax_gauge.plot(np.cos(theta), np.sin(theta), color="#ddd", linewidth=12, solid_capstyle="round")

    filled_theta = np.linspace(0, np.pi * prob, 100)
    color = COLORS.get(tier, COLORS["primary"])
    ax_gauge.plot(np.cos(filled_theta), np.sin(filled_theta), color=color, linewidth=12, solid_capstyle="round")

    ax_gauge.text(0, 0.3, f"{prob:.0%}", ha="center", va="center", fontsize=36, fontweight="bold", color=color)
    ax_gauge.text(0, 0.0, f"{tier.upper()} RISK", ha="center", va="center", fontsize=14, fontweight="bold", color=COLORS["dark"])
    ax_gauge.text(0, -0.25, sample_cid, ha="center", va="center", fontsize=11, color="#666")

    if rec.get("estimated_ltv_at_risk", 0) > 0:
        ax_gauge.text(0, -0.45, f"LTV at Risk: ${rec['estimated_ltv_at_risk']:,.0f}",
                      ha="center", va="center", fontsize=12, color=COLORS["critical"])

    ax_gauge.set_xlim(-1.3, 1.3)
    ax_gauge.set_ylim(-0.6, 1.3)
    ax_gauge.set_aspect("equal")
    ax_gauge.axis("off")
    ax_gauge.set_title("Churn Risk Score", fontsize=14, fontweight="bold", pad=10)

    # Right: Recommended actions
    ax_rec = axes[1]
    ax_rec.axis("off")
    ax_rec.set_title("Recommended Retention Actions", fontsize=14, fontweight="bold", pad=10)

    actions = rec.get("recommended_actions", [])[:4]
    if actions:
        y_start = 0.90
        for i, action in enumerate(actions):
            y = y_start - i * 0.22
            roi_text = f"ROI: {action['roi']:.1f}x" if action["roi"] > 0 else f"Cost: ${action['cost']}"
            roi_color = COLORS["low"] if action["roi"] > 0 else COLORS["high"]

            ax_rec.text(0.02, y, f"{i+1}.", fontsize=13, fontweight="bold", color=COLORS["dark"],
                       transform=ax_rec.transAxes)
            ax_rec.text(0.08, y, action["action_name"], fontsize=12, fontweight="bold", color=COLORS["dark"],
                       transform=ax_rec.transAxes)
            ax_rec.text(0.08, y - 0.06, action.get("reason", "")[:70], fontsize=9, color="#666",
                       transform=ax_rec.transAxes)
            ax_rec.text(0.85, y, roi_text, fontsize=11, fontweight="bold", color=roi_color,
                       transform=ax_rec.transAxes, ha="right")
    else:
        ax_rec.text(0.5, 0.5, "No high-ROI actions for this customer",
                   ha="center", va="center", fontsize=12, color="#999", transform=ax_rec.transAxes)

    fig.suptitle("Customer Deep Dive — Retention Intelligence", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "customer_deep_dive.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: customer_deep_dive.png (customer: {sample_cid})")


def plot_overview_dashboard(predictions: pd.DataFrame, features: pd.DataFrame, metadata: dict):
    """Combined overview dashboard image."""
    fig = plt.figure(figsize=(16, 10))

    # Title bar
    fig.text(0.5, 0.97, "Customer Retention Intelligence System", ha="center",
             fontsize=20, fontweight="bold", color=COLORS["dark"])
    fig.text(0.5, 0.94, f"Model AUC: {metadata.get('cv_auc', 0):.3f}  |  "
             f"{len(predictions)} customers  |  "
             f"{(predictions['risk_tier'].isin(['critical','high'])).sum()} at risk",
             ha="center", fontsize=12, color="#666")

    # 2x2 grid
    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4)

    # 1: Risk distribution
    tier_order = ["critical", "high", "medium", "low"]
    counts = predictions["risk_tier"].value_counts()
    bars = ax1.bar(tier_order, [counts.get(t, 0) for t in tier_order],
                   color=[COLORS[t] for t in tier_order], edgecolor="white")
    for bar, tier in zip(bars, tier_order):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(counts.get(tier, 0)), ha="center", fontweight="bold", fontsize=10)
    ax1.set_title("Risk Distribution", fontweight="bold")
    ax1.set_ylabel("Customers")

    # 2: Churn probability histogram
    ax2.hist(predictions["churn_probability"], bins=35, color=COLORS["primary"],
             edgecolor="white", alpha=0.85)
    ax2.axvline(x=metadata.get("optimal_threshold", 0.5), color=COLORS["critical"],
                linestyle="--", linewidth=1.5, label=f"Threshold")
    ax2.legend(fontsize=9)
    ax2.set_title("Churn Probability Distribution", fontweight="bold")
    ax2.set_xlabel("Churn Probability")

    # 3: Revenue at risk by tier
    merged = predictions.merge(features[["customer_id", "monthly_revenue"]], on="customer_id")
    merged["revenue_at_risk"] = merged["monthly_revenue"] * merged["churn_probability"]
    rev_by_tier = merged.groupby("risk_tier")["revenue_at_risk"].sum()
    ax3.bar(tier_order, [rev_by_tier.get(t, 0) for t in tier_order],
            color=[COLORS[t] for t in tier_order], edgecolor="white")
    ax3.set_title("Monthly Revenue at Risk by Tier", fontweight="bold")
    ax3.set_ylabel("Revenue ($)")
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # 4: Feature importance (top 8)
    try:
        importance = pd.read_csv("data/outputs/feature_importance.csv")
        top8 = importance.head(8).sort_values("mean_abs_shap")
        ax4.barh(top8["feature"].str.replace("_", " ").str.title(),
                 top8["mean_abs_shap"], color=COLORS["primary"], edgecolor="white")
        ax4.set_title("Top Risk Factors (SHAP)", fontweight="bold")
        ax4.set_xlabel("Mean |SHAP|")
    except Exception:
        ax4.text(0.5, 0.5, "Feature importance\nnot available", ha="center", va="center")
        ax4.set_title("Top Risk Factors", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_DIR / "dashboard_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: dashboard_overview.png")


def plot_api_response_example():
    """Render a formatted API response as an image."""
    example = {
        "customer_id": "CUST-00127",
        "churn_prediction": {
            "churn_probability": 0.78,
            "risk_tier": "high",
            "top_risk_factors": [
                {"feature": "logins_7d", "shap_value": 0.18, "direction": "increases_churn"},
                {"feature": "support_tickets_30d", "shap_value": 0.14, "direction": "increases_churn"},
            ]
        },
        "feedback_intelligence": {
            "sentiment": "negative",
            "dominant_topic": "billing complaints",
            "churn_signals": ["pricing_concern", "support_dissatisfaction"],
            "evidence_snippets": ["Pricing increase was not communicated well."]
        },
        "recommendations": {
            "recommended_actions": [
                {"action_name": "Billing Plan Optimization", "roi": 3.2, "cost": 300},
                {"action_name": "Priority Support Escalation", "roi": 2.1, "cost": 125},
            ],
            "estimated_ltv_at_risk": 4201.25
        }
    }

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis("off")

    text = json.dumps(example, indent=2)
    ax.text(0.02, 0.98, "POST /predict  →  Response:", fontsize=13, fontweight="bold",
            color=COLORS["dark"], va="top", transform=ax.transAxes,
            fontfamily="monospace")
    ax.text(0.02, 0.90, text, fontsize=8.5, va="top", transform=ax.transAxes,
            fontfamily="monospace", color="#333",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f4f4", edgecolor="#ddd"))

    fig.tight_layout()
    fig.savefig(OUT_DIR / "api_response_example.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: api_response_example.png")


def main():
    import pickle

    print("Generating output visualizations...")

    predictions = pd.read_csv("data/outputs/predictions.csv")
    features = pd.read_csv("data/processed/features.csv")
    importance = pd.read_csv("data/outputs/feature_importance.csv")

    with open("data/models/model_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)

    with open("data/outputs/recommendations.json", "r") as f:
        recommendations = json.load(f)

    plot_risk_distribution(predictions)
    plot_churn_probability_histogram(predictions)
    plot_feature_importance(importance)
    plot_customer_deep_dive(predictions, recommendations)
    plot_overview_dashboard(predictions, features, metadata)
    plot_api_response_example()

    print(f"\nAll visuals saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
