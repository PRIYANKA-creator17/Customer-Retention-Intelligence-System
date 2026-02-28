"""End-to-end orchestration pipeline: data -> features -> model -> NLP -> recommendations.

This module wires together every stage. It is invoked by scripts/train.py
(for training) and scripts/batch_inference.py (for scoring).
The API (src/api/main.py) NEVER imports this module — it only loads
pre-computed artifacts.
"""

import json
import pickle
from pathlib import Path
from datetime import datetime

from src.data.generate_synthetic import main as generate_data
from src.data.ingest import ingest_all
from src.features.engineer import build_feature_matrix
from src.models.churn_model import train_model, load_model, predict
from src.nlp.feedback_intelligence import FeedbackIntelligence
from src.explainability.shap_explainer import ChurnExplainer
from src.recommendations.engine import RetentionRecommender
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ========================================================================== #
#  Full training pipeline                                                     #
# ========================================================================== #

def run_training_pipeline(
    skip_data_gen: bool = False,
    skip_nlp: bool = False,
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    models_dir: str = "data/models",
    outputs_dir: str = "data/outputs",
):
    """Train the model and produce all artifacts.

    Steps:
        1. (Optional) Generate synthetic data
        2. Ingest raw CSVs
        3. Engineer features
        4. Train churn model (temporal split + CV + holdout)
        5. Generate predictions + SHAP explanations
        6. (Optional) Run NLP feedback intelligence
        7. Generate retention recommendations + revenue projection
    """
    start = datetime.now()
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE")
    logger.info("=" * 60)

    Path(outputs_dir).mkdir(parents=True, exist_ok=True)

    # --- 1. Data generation ---------------------------------------------
    if not skip_data_gen:
        logger.info("[1/7] Generating synthetic data...")
        generate_data(output_dir=raw_dir)
    else:
        logger.info("[1/7] Skipping data generation (using existing data)")

    # --- 2. Data ingestion ----------------------------------------------
    logger.info("[2/7] Ingesting data...")
    customers, transactions, feedback = ingest_all(raw_dir)

    # --- 3. Feature engineering -----------------------------------------
    logger.info("[3/7] Engineering features...")
    features = build_feature_matrix(
        customers, transactions, feedback,
        save_path=f"{processed_dir}/features.csv",
    )

    # --- 4. Model training ----------------------------------------------
    logger.info("[4/7] Training churn model...")
    train_result = train_model(features, save_dir=models_dir)
    model = train_result["model"]
    metadata = train_result["metadata"]

    # --- 5. Predictions + explainability --------------------------------
    logger.info("[5/7] Generating predictions and explanations...")
    predictions = predict(model, metadata, features)
    predictions.to_csv(f"{outputs_dir}/predictions.csv", index=False)

    explainer = ChurnExplainer(model, metadata["feature_columns"])
    shap_df = explainer.explain_batch(features)
    shap_df.to_csv(f"{outputs_dir}/shap_values.csv", index=False)

    importance = explainer.get_global_importance(features)
    importance.to_csv(f"{outputs_dir}/feature_importance.csv", index=False)
    logger.info(f"Top 5 features:\n{importance.head(5).to_string()}")

    # --- 6. NLP feedback intelligence -----------------------------------
    feedback_intel = {}
    if not skip_nlp:
        logger.info("[6/7] Running feedback intelligence (NLP)...")
        fi = FeedbackIntelligence(n_topics=8)
        analyzed_fb = fi.analyze_all(feedback)
        analyzed_fb.to_csv(f"{outputs_dir}/analyzed_feedback.csv", index=False)

        for cid in predictions["customer_id"].unique():
            feedback_intel[cid] = fi.get_customer_intelligence(analyzed_fb, cid)

        with open(f"{outputs_dir}/feedback_intelligence.pkl", "wb") as f:
            pickle.dump(feedback_intel, f)
    else:
        logger.info("[6/7] Skipping NLP pipeline")

    # --- 7. Recommendations + revenue projection ------------------------
    logger.info("[7/7] Generating retention recommendations...")
    recommender = RetentionRecommender()
    recommendations = recommender.recommend_batch(predictions, features, feedback_intel)

    with open(f"{outputs_dir}/recommendations.json", "w") as f:
        json.dump(recommendations, f, indent=2, default=str)

    # Revenue projection report
    revenue_report = recommender.generate_revenue_projection(recommendations, predictions, features)
    with open(f"{outputs_dir}/revenue_projection_report.json", "w") as f:
        json.dump(revenue_report, f, indent=2)

    # --- Summary --------------------------------------------------------
    elapsed = (datetime.now() - start).total_seconds()
    test_metrics = metadata.get("training_metrics", {}).get("test_holdout", {})

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"  Version: {metadata.get('version', 'N/A')}")
    logger.info(f"  Duration: {elapsed:.1f}s")
    logger.info(f"  Customers: {len(predictions)}")
    logger.info(f"  Test ROC-AUC: {test_metrics.get('roc_auc', 'N/A')}")
    logger.info(f"  Test PR-AUC: {test_metrics.get('pr_auc', 'N/A')}")
    logger.info(f"  At-risk (critical+high): {len(predictions[predictions['risk_tier'].isin(['critical', 'high'])])}")
    logger.info(f"  Net ROI: {revenue_report['net_roi']:.1f}x")
    logger.info(f"  Outputs: {outputs_dir}/")
    logger.info("=" * 60)

    return {
        "predictions": predictions,
        "features": features,
        "recommendations": recommendations,
        "metadata": metadata,
        "revenue_report": revenue_report,
    }


# ========================================================================== #
#  Batch inference pipeline (no training)                                     #
# ========================================================================== #

def run_batch_inference(
    features_path: str = "data/processed/features.csv",
    models_dir: str = "data/models",
    outputs_dir: str = "data/outputs",
    skip_nlp: bool = True,
    feedback_path: str = None,
):
    """Score all customers using a pre-trained model. No training occurs.

    This is the production scoring entrypoint — called on a schedule or
    triggered when new data lands.
    """
    import pandas as pd

    start = datetime.now()
    logger.info("=" * 60)
    logger.info("BATCH INFERENCE PIPELINE")
    logger.info("=" * 60)

    Path(outputs_dir).mkdir(parents=True, exist_ok=True)

    # Load artifacts
    features = pd.read_csv(features_path)
    model, metadata = load_model(models_dir)
    logger.info(f"Model version: {metadata.get('version', 'unknown')}")

    # Predictions
    predictions = predict(model, metadata, features)
    predictions.to_csv(f"{outputs_dir}/predictions.csv", index=False)

    # SHAP
    explainer = ChurnExplainer(model, metadata["feature_columns"])
    shap_df = explainer.explain_batch(features)
    shap_df.to_csv(f"{outputs_dir}/shap_values.csv", index=False)
    importance = explainer.get_global_importance(features)
    importance.to_csv(f"{outputs_dir}/feature_importance.csv", index=False)

    # Feedback intelligence (optional)
    feedback_intel = {}
    fb_intel_path = Path(outputs_dir) / "feedback_intelligence.pkl"
    if fb_intel_path.exists():
        with open(fb_intel_path, "rb") as f:
            feedback_intel = pickle.load(f)
        logger.info(f"Loaded cached feedback intelligence ({len(feedback_intel)} customers)")

    # Recommendations
    recommender = RetentionRecommender()
    recommendations = recommender.recommend_batch(predictions, features, feedback_intel)
    with open(f"{outputs_dir}/recommendations.json", "w") as f:
        json.dump(recommendations, f, indent=2, default=str)

    # Revenue projection
    revenue_report = recommender.generate_revenue_projection(recommendations, predictions, features)
    with open(f"{outputs_dir}/revenue_projection_report.json", "w") as f:
        json.dump(revenue_report, f, indent=2)

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"Batch inference complete in {elapsed:.1f}s | {len(predictions)} customers scored")
    return predictions, recommendations


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run retention intelligence pipeline")
    parser.add_argument("--mode", choices=["train", "infer"], default="train")
    parser.add_argument("--skip-data-gen", action="store_true")
    parser.add_argument("--skip-nlp", action="store_true")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--models-dir", default="data/models")
    parser.add_argument("--outputs-dir", default="data/outputs")
    args = parser.parse_args()

    if args.mode == "train":
        run_training_pipeline(
            skip_data_gen=args.skip_data_gen,
            skip_nlp=args.skip_nlp,
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            models_dir=args.models_dir,
            outputs_dir=args.outputs_dir,
        )
    else:
        run_batch_inference(
            features_path=f"{args.processed_dir}/features.csv",
            models_dir=args.models_dir,
            outputs_dir=args.outputs_dir,
        )
