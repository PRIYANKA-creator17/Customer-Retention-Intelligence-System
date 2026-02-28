"""Streamlit dashboard for Customer Retention Intelligence System."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import os

# --- Page Config ---
st.set_page_config(
    page_title="Customer Retention Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

TIER_COLORS = {
    "critical": "#e74c3c",
    "high": "#e67e22",
    "medium": "#f1c40f",
    "low": "#2ecc71",
}


# ========================================================================== #
#  Data fetchers (cached)                                                     #
# ========================================================================== #

@st.cache_data(ttl=300)
def fetch_summary():
    try:
        return requests.get(f"{API_BASE}/dashboard/summary", timeout=10).json()
    except Exception:
        return None


@st.cache_data(ttl=300)
def fetch_predictions():
    try:
        data = requests.post(f"{API_BASE}/predict/batch", json={}, timeout=30).json()
        return pd.DataFrame(data["predictions"])
    except Exception:
        return None


@st.cache_data(ttl=300)
def fetch_feature_importance():
    try:
        return pd.DataFrame(requests.get(f"{API_BASE}/features/importance", timeout=10).json())
    except Exception:
        return None


@st.cache_data(ttl=300)
def fetch_model_metrics():
    try:
        return requests.get(f"{API_BASE}/model/metrics", timeout=10).json()
    except Exception:
        return None


def fetch_customer_detail(customer_id: str):
    try:
        resp = requests.post(f"{API_BASE}/predict", json={"customer_id": customer_id}, timeout=15)
        return resp.json() if resp.status_code == 200 else None
    except Exception:
        return None


def fetch_explanation(customer_id: str):
    try:
        resp = requests.get(f"{API_BASE}/customers/{customer_id}/explain", timeout=10)
        return resp.json() if resp.status_code == 200 else None
    except Exception:
        return None


def fetch_simulation(budget: float):
    try:
        resp = requests.post(f"{API_BASE}/simulate", json={"budget_limit": budget}, timeout=30)
        return resp.json() if resp.status_code == 200 else None
    except Exception:
        return None


# ========================================================================== #
#  Sidebar                                                                    #
# ========================================================================== #

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Risk Analysis", "Customer Deep Dive", "Feature Importance", "Simulation"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Customer Retention Intelligence**")
summary_quick = fetch_summary()
if summary_quick:
    st.sidebar.markdown(f"Model: `{summary_quick.get('model_version', 'N/A')}`")


# ========================================================================== #
#  OVERVIEW PAGE                                                              #
# ========================================================================== #

if page == "Overview":
    st.title("Customer Retention Intelligence Dashboard")
    st.markdown("Real-time churn risk monitoring with explainable insights and actionable recommendations.")

    summary = fetch_summary()
    if summary is None:
        st.error("Cannot connect to the API. Make sure the API server is running on localhost:8000.")
        st.info("Start the API with: `make serve`  or  `python scripts/serve_api.py`")
        st.stop()

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{summary['total_customers']:,}")
    col2.metric("Customers At Risk", f"{summary['customers_at_risk']:,}")
    col3.metric("Avg Churn Probability", f"{summary['average_churn_probability']:.1%}")
    col4.metric("Monthly Revenue at Risk", f"${summary['monthly_revenue_at_risk']:,.0f}")

    st.markdown("---")

    # Risk distribution + model metrics
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Risk Distribution")
        risk_data = summary["risk_distribution"]
        tier_order = ["critical", "high", "medium", "low"]
        risk_df = pd.DataFrame([
            {"tier": t, "count": risk_data.get(t, 0)} for t in tier_order
        ])
        fig = px.bar(risk_df, x="tier", y="count", color="tier",
                     color_discrete_map=TIER_COLORS, title="Customers by Risk Tier")
        fig.update_layout(showlegend=False, xaxis_title="Risk Tier", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Model Performance")
        mm = summary.get("model_metrics", {})
        mc1, mc2 = st.columns(2)
        mc1.metric("Test ROC-AUC", f"{mm.get('roc_auc', 0):.4f}")
        mc2.metric("Test PR-AUC", f"{mm.get('pr_auc', 0):.4f}")
        mc3, mc4 = st.columns(2)
        mc3.metric("Recall@10%", f"{mm.get('recall_at_10pct', 0):.2%}")
        mc4.metric("F1 Score", f"{mm.get('f1_score', 0):.4f}")

        predictions = fetch_predictions()
        if predictions is not None:
            fig2 = px.histogram(predictions, x="churn_probability", nbins=50,
                                title="Churn Probability Distribution",
                                color_discrete_sequence=["#3498db"])
            fig2.update_layout(xaxis_title="Churn Probability", yaxis_title="Count")
            st.plotly_chart(fig2, use_container_width=True)

    # Revenue report
    rev = summary.get("revenue_report")
    if rev:
        st.markdown("---")
        st.subheader("Revenue Impact Summary")
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Annual Revenue", f"${rev.get('annual_revenue', 0):,.0f}")
        rc2.metric("Monthly at Risk", f"${rev.get('monthly_revenue_at_risk', 0):,.0f}")
        rc3.metric("Intervention Cost", f"${rev.get('total_intervention_cost', 0):,.0f}")
        rc4.metric("Expected Recovery", f"${rev.get('total_expected_recovery', 0):,.0f}")


# ========================================================================== #
#  RISK ANALYSIS PAGE                                                         #
# ========================================================================== #

elif page == "Risk Analysis":
    st.title("Risk Analysis")

    predictions = fetch_predictions()
    if predictions is None:
        st.error("Cannot fetch predictions. Ensure the API is running.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        selected_tiers = st.multiselect(
            "Filter by Risk Tier",
            ["critical", "high", "medium", "low"],
            default=["critical", "high"],
        )
    with col2:
        min_prob = st.slider("Minimum Churn Probability", 0.0, 1.0, 0.4, 0.05)

    filtered = predictions[
        (predictions["risk_tier"].isin(selected_tiers))
        & (predictions["churn_probability"] >= min_prob)
    ].sort_values("churn_probability", ascending=False)

    st.subheader(f"At-Risk Customers ({len(filtered)})")
    st.dataframe(
        filtered[["customer_id", "churn_probability", "risk_tier"]].reset_index(drop=True),
        use_container_width=True,
        height=400,
    )


# ========================================================================== #
#  CUSTOMER DEEP DIVE PAGE                                                    #
# ========================================================================== #

elif page == "Customer Deep Dive":
    st.title("Customer Deep Dive")
    customer_id = st.text_input("Enter Customer ID", value="CUST-00001")

    if st.button("Analyze") or customer_id:
        detail = fetch_customer_detail(customer_id)
        if detail is None:
            st.warning(f"Customer {customer_id} not found or API unavailable.")
            st.stop()

        churn = detail["churn_prediction"]
        rec = detail["recommendations"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Churn Probability", f"{churn['churn_probability']:.1%}")
        c2.metric("Risk Tier", churn["risk_tier"].upper())
        c3.metric("LTV at Risk", f"${rec['estimated_ltv_at_risk']:,.0f}")

        st.markdown("---")

        # Risk factors
        st.subheader("Top Risk Factors (SHAP)")
        factors = churn.get("top_risk_factors", [])
        if factors:
            factors_df = pd.DataFrame(factors)
            fig = px.bar(
                factors_df.head(8), x="shap_value", y="feature",
                orientation="h", color="direction",
                color_discrete_map={"increases_churn": "#e74c3c", "decreases_churn": "#2ecc71"},
                title="Feature Impact on Churn Risk",
            )
            fig.update_layout(yaxis={"autorange": "reversed"})
            st.plotly_chart(fig, use_container_width=True)

        # Narrative
        explanation = fetch_explanation(customer_id)
        if explanation and "narrative" in explanation:
            st.subheader("Risk Narrative")
            st.info(explanation["narrative"])

        # Feedback intelligence
        fb = detail.get("feedback_intelligence")
        if fb:
            st.subheader("Feedback Intelligence")
            fc1, fc2 = st.columns(2)
            fc1.metric("Sentiment", fb["sentiment"].upper())
            fc2.metric("Dominant Topic", fb["dominant_topic"][:50])

            if fb.get("evidence_snippets"):
                st.markdown("**Evidence Snippets:**")
                for snippet in fb["evidence_snippets"]:
                    st.markdown(f"- _{snippet}_")
            if fb.get("churn_signals"):
                st.markdown(f"**Detected Churn Signals:** {', '.join(fb['churn_signals'])}")

        # Recommendations
        st.subheader("Recommended Retention Actions")
        actions = rec.get("recommended_actions", [])
        if actions:
            for i, action in enumerate(actions):
                with st.expander(f"{i + 1}. {action['action_name']} (ROI: {action['roi']:.1f}x)"):
                    st.markdown(f"**Reason:** {action.get('reason', 'N/A')}")
                    st.markdown(f"**Expected Lift:** {action['expected_retention_lift']:.0%}")
                    st.markdown(f"**Cost:** ${action['cost']}")
                    st.markdown(f"**Expected Recovery:** ${action['expected_recovery']:,.0f}")


# ========================================================================== #
#  FEATURE IMPORTANCE PAGE                                                    #
# ========================================================================== #

elif page == "Feature Importance":
    st.title("Global Feature Importance")

    importance = fetch_feature_importance()
    if importance is None:
        st.error("Cannot fetch feature importance. Ensure the API is running.")
        st.stop()

    fig = px.bar(
        importance.head(15), x="mean_abs_shap", y="feature",
        orientation="h", title="Top 15 Features by Mean |SHAP|",
        color_discrete_sequence=["#3498db"],
    )
    fig.update_layout(yaxis={"autorange": "reversed"}, xaxis_title="Mean |SHAP Value|")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(importance, use_container_width=True)


# ========================================================================== #
#  SIMULATION PAGE                                                            #
# ========================================================================== #

elif page == "Simulation":
    st.title("What-If Budget Simulation")
    st.markdown(
        "Explore how different intervention budgets affect churn reduction "
        "and revenue recovery."
    )

    budget = st.slider(
        "Monthly Intervention Budget ($)",
        min_value=5000,
        max_value=200000,
        value=50000,
        step=5000,
        format="$%d",
    )

    if st.button("Run Simulation"):
        with st.spinner("Simulating..."):
            result = fetch_simulation(float(budget))

        if result is None:
            st.error("Simulation failed. Ensure the API is running.")
            st.stop()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Budget Used", f"${result['total_cost']:,.0f}")
        c2.metric("Revenue Saved", f"${result['total_revenue_saved']:,.0f}")
        c3.metric("Net ROI", f"{result['net_roi']:.1f}x")
        c4.metric("Customers Covered", f"{result['customers_covered']:,}")

        st.metric("Estimated Churn Reduction", f"{result['estimated_churn_reduction']:.1%}")

        st.markdown("---")
        st.markdown("### Scenario Comparison")

        # Run multiple scenarios for comparison chart
        scenarios = [10000, 25000, 50000, 100000, 150000]
        scenario_results = []
        for b in scenarios:
            r = fetch_simulation(float(b))
            if r:
                scenario_results.append({
                    "Budget": f"${b:,}",
                    "Revenue Saved": r["total_revenue_saved"],
                    "Net ROI": r["net_roi"],
                    "Customers Covered": r["customers_covered"],
                })

        if scenario_results:
            sc_df = pd.DataFrame(scenario_results)
            fig = px.bar(sc_df, x="Budget", y="Revenue Saved",
                         title="Revenue Saved by Budget Level",
                         color_discrete_sequence=["#2ecc71"])
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(sc_df, use_container_width=True)
