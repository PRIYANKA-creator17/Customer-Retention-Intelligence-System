"""Churn prediction model: training, evaluation, inference, and versioning.

Key production improvements over v1:
    - Temporal train/test split (no future-leak)
    - Expanded metrics: ROC-AUC, PR-AUC, Brier, Recall@TopK, calibration
    - JSON-based metadata (human-readable, no raw pickle reliance)
    - Optional MLflow experiment tracking
    - Clean separation of train vs. predict
"""

import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)
import lightgbm as lgb

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Features to exclude from training
EXCLUDE_COLS = {"customer_id", "churned"}

# Optional MLflow
try:
    import mlflow
    import mlflow.lightgbm

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


# ========================================================================== #
#  Helpers                                                                    #
# ========================================================================== #

def get_feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in EXCLUDE_COLS]


def _generate_version_tag() -> str:
    """Produce a unique, sortable version tag."""
    project_version = settings["project"]["version"]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"v{project_version}_{ts}"


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute comprehensive evaluation metrics for a binary classifier."""
    y_pred = (y_prob >= threshold).astype(int)
    n = len(y_true)
    actual_positives = int(y_true.sum())

    # Core probabilistic metrics
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)

    # Threshold-dependent classification metrics
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Recall @ Top-K%  (business-critical: how many churners do we catch?)
    sorted_idx = np.argsort(y_prob)[::-1]
    recall_at_10 = float(y_true[sorted_idx[: max(1, int(n * 0.10))]].sum() / max(actual_positives, 1))
    recall_at_20 = float(y_true[sorted_idx[: max(1, int(n * 0.20))]].sum() / max(actual_positives, 1))

    return {
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "recall_at_10pct": round(recall_at_10, 4),
        "recall_at_20pct": round(recall_at_20, 4),
        "optimal_threshold": round(float(threshold), 4),
        "n_samples": n,
        "n_positives": actual_positives,
        "prevalence": round(actual_positives / max(n, 1), 4),
    }


# ========================================================================== #
#  Temporal split                                                             #
# ========================================================================== #

def temporal_train_test_split(
    features: pd.DataFrame, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split customers temporally: train on older customers, test on newer.

    Uses tenure_days as the temporal proxy -- higher tenure = signed up earlier.
    This simulates the real deployment pattern: train on historical behaviour,
    predict for recently acquired customers.
    """
    sorted_df = features.sort_values("tenure_days", ascending=False).reset_index(drop=True)
    split_idx = int(len(sorted_df) * (1 - test_size))
    train = sorted_df.iloc[:split_idx].copy()
    test = sorted_df.iloc[split_idx:].copy()

    logger.info(
        f"Temporal split: train={len(train)} (tenure>={train['tenure_days'].min()}d) "
        f"test={len(test)} (tenure<={test['tenure_days'].max()}d)"
    )
    return train, test


# ========================================================================== #
#  Training                                                                   #
# ========================================================================== #

def train_model(features: pd.DataFrame, save_dir: str = "data/models") -> dict:
    """Train LightGBM churn classifier with temporal holdout + cross-validation.

    Pipeline:
        1. Temporal train/test split
        2. Stratified K-fold CV on train set (for threshold tuning)
        3. Evaluate on held-out test set (final reported metrics)
        4. Retrain final model on all data for production deployment
        5. Save versioned artifacts (model + JSON metadata + metrics)
        6. Optionally log to MLflow
    """
    feat_cols = get_feature_columns(features)
    split_strategy = settings["data"].get("split_strategy", "temporal")
    test_size = settings["data"].get("test_size", 0.2)
    version_tag = _generate_version_tag()

    # --- Step 1: Split --------------------------------------------------
    if split_strategy == "temporal":
        train_df, test_df = temporal_train_test_split(features, test_size)
    else:
        from sklearn.model_selection import train_test_split
        train_df, test_df = train_test_split(
            features, test_size=test_size, stratify=features["churned"],
            random_state=settings["data"]["random_state"],
        )

    X_train, y_train = train_df[feat_cols].values, train_df["churned"].values
    X_test, y_test = test_df[feat_cols].values, test_df["churned"].values

    logger.info(f"Training on {X_train.shape[0]} samples, {X_train.shape[1]} features")
    logger.info(f"Test holdout: {X_test.shape[0]} samples")
    logger.info(f"Train churn rate: {y_train.mean():.2%}  |  Test churn rate: {y_test.mean():.2%}")

    # --- Step 2: Cross-validated threshold tuning on train set -----------
    params = settings["churn_model"]["hyperparameters"]["lightgbm"]
    n_folds = settings["churn_model"]["cv_folds"]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    cv_probs = np.zeros(len(y_train))
    fold_aucs = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        Xtr, Xval = X_train[tr_idx], X_train[val_idx]
        ytr, yval = y_train[tr_idx], y_train[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            Xtr, ytr,
            eval_set=[(Xval, yval)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        cv_probs[val_idx] = model.predict_proba(Xval)[:, 1]
        fold_auc = roc_auc_score(yval, cv_probs[val_idx])
        fold_aucs.append(fold_auc)
        logger.info(f"  Fold {fold + 1}/{n_folds} AUC: {fold_auc:.4f}")

    # Find optimal threshold via F1 on CV predictions
    precisions, recalls, thresholds = precision_recall_curve(y_train, cv_probs)
    f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    optimal_threshold = float(thresholds[np.argmax(f1s)])
    logger.info(f"Optimal threshold (max F1 on train CV): {optimal_threshold:.3f}")

    # CV metrics on train
    cv_metrics = compute_metrics(y_train, cv_probs, optimal_threshold)
    logger.info(f"Train CV  ROC-AUC={cv_metrics['roc_auc']}  PR-AUC={cv_metrics['pr_auc']}")

    # --- Step 3: Evaluate on held-out test set ---------------------------
    eval_model = lgb.LGBMClassifier(**params)
    eval_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    test_probs = eval_model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_probs, optimal_threshold)

    logger.info(f"Test Holdout  ROC-AUC={test_metrics['roc_auc']}  PR-AUC={test_metrics['pr_auc']}")
    logger.info(f"  Recall@10%={test_metrics['recall_at_10pct']}  Recall@20%={test_metrics['recall_at_20pct']}")
    logger.info(f"  Brier={test_metrics['brier_score']}  F1={test_metrics['f1_score']}")

    test_preds = (test_probs >= optimal_threshold).astype(int)
    logger.info(f"\n{classification_report(y_test, test_preds, target_names=['retained', 'churned'])}")

    # --- Step 4: Train final model on ALL data for production deployment --
    X_all = features[feat_cols].values
    y_all = features["churned"].values
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X_all, y_all)

    # --- Step 5: Save versioned artifacts --------------------------------
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    with open(save_path / "churn_model.pkl", "wb") as f:
        pickle.dump(final_model, f)

    # JSON metadata (human-readable, version-tracked)
    metadata = {
        "version": version_tag,
        "trained_at": datetime.now().isoformat(),
        "feature_columns": feat_cols,
        "optimal_threshold": optimal_threshold,
        "training_metrics": {
            "cv": cv_metrics,
            "test_holdout": test_metrics,
        },
        "config_snapshot": {
            "algorithm": settings["churn_model"]["algorithm"],
            "hyperparameters": params,
            "cv_folds": n_folds,
            "split_strategy": split_strategy,
            "test_size": test_size,
        },
        "n_samples": len(features),
        "churn_rate": float(y_all.mean()),
    }

    with open(save_path / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    # Also save as pickle for backward-compat with API loading
    with open(save_path / "model_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    # Standalone training_metrics.json for CI/dashboards
    with open(save_path / "training_metrics.json", "w") as f:
        json.dump(metadata["training_metrics"], f, indent=2)

    logger.info(f"Artifacts saved to {save_path}  (version: {version_tag})")

    # --- Step 6: Optional MLflow tracking --------------------------------
    mlflow_cfg = settings.get("mlflow", {})
    if MLFLOW_AVAILABLE and mlflow_cfg.get("enabled", False):
        try:
            mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "mlruns"))
            mlflow.set_experiment(mlflow_cfg.get("experiment_name", "customer-retention-churn"))
            with mlflow.start_run(run_name=version_tag):
                mlflow.log_params(params)
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})
                mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items() if isinstance(v, (int, float))})
                mlflow.lightgbm.log_model(final_model, "model")
                mlflow.log_artifact(str(save_path / "model_metadata.json"))
            logger.info("MLflow run logged successfully")
        except Exception as e:
            logger.warning(f"MLflow logging failed (non-fatal): {e}")

    return {
        "model": final_model,
        "metadata": metadata,
        "cv_probs": cv_probs,
        "test_probs": test_probs,
        "train_df": train_df,
        "test_df": test_df,
    }


# ========================================================================== #
#  Inference (no training logic)                                              #
# ========================================================================== #

def load_model(model_dir: str = "data/models") -> tuple:
    """Load trained model and metadata.

    Prefers JSON metadata; falls back to pickle for backward compatibility.
    """
    model_dir = Path(model_dir)

    with open(model_dir / "churn_model.pkl", "rb") as f:
        model = pickle.load(f)

    json_path = model_dir / "model_metadata.json"
    pkl_path = model_dir / "model_metadata.pkl"

    if json_path.exists():
        with open(json_path, "r") as f:
            metadata = json.load(f)
    elif pkl_path.exists():
        with open(pkl_path, "rb") as f:
            metadata = pickle.load(f)
    else:
        raise FileNotFoundError(f"No metadata found in {model_dir}")

    version = metadata.get("version", "unknown")
    test_metrics = metadata.get("training_metrics", {}).get("test_holdout", {})
    logger.info(
        f"Model loaded (version={version}) "
        f"| Test ROC-AUC={test_metrics.get('roc_auc', 'N/A')} "
        f"| Test PR-AUC={test_metrics.get('pr_auc', 'N/A')}"
    )
    return model, metadata


def predict(model, metadata: dict, features: pd.DataFrame) -> pd.DataFrame:
    """Run churn prediction on feature matrix. Pure inference -- no training."""
    feat_cols = metadata["feature_columns"]
    threshold = metadata["optimal_threshold"]

    X = features[feat_cols].values
    probs = model.predict_proba(X)[:, 1]

    risk_tiers = settings["recommendations"]["risk_tiers"]

    def assign_tier(p):
        if p >= risk_tiers["critical"]:
            return "critical"
        elif p >= risk_tiers["high"]:
            return "high"
        elif p >= risk_tiers["medium"]:
            return "medium"
        return "low"

    results = pd.DataFrame({
        "customer_id": features["customer_id"].values,
        "churn_probability": probs,
        "risk_tier": [assign_tier(p) for p in probs],
        "predicted_churn": (probs >= threshold).astype(int),
    })

    logger.info(
        f"Predictions: {results['predicted_churn'].sum()}/{len(results)} predicted to churn "
        f"({results['predicted_churn'].mean():.1%})"
    )
    return results
