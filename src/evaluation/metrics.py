"""Evaluation metrics and SHAP explainability helpers."""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    roc_auc_score,
    silhouette_score,
)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics: MAE, MSE, RMSE, R2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Compute classification metrics including confusion matrix and optional ROC-AUC."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score_safe(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist() if labels else confusion_matrix(y_true, y_pred).tolist()

    roc_auc = None
    if y_proba is not None:
        try:
            if y_proba.shape[1] == 2:
                roc_auc = round(float(roc_auc_score(y_true, y_proba[:, 1])), 4)
            else:
                roc_auc = round(float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")), 4)
        except Exception:
            roc_auc = None

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "labels": labels or sorted(list(set(y_true))),
    }


def recall_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import recall_score
    return float(recall_score(y_true, y_pred, average="weighted", zero_division=0))


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute Silhouette Score and Davies-Bouldin Index for clustering."""
    unique = set(labels)
    if len(unique) < 2:
        return {"silhouette_score": 0.0, "davies_bouldin_index": 0.0}
    return {
        "silhouette_score": round(float(silhouette_score(X, labels)), 4),
        "davies_bouldin_index": round(float(davies_bouldin_score(X, labels)), 4),
    }


def compute_shap_summary(model: Any, X_sample: pd.DataFrame, feature_names: list[str], max_rows: int = 50) -> list[dict[str, Any]]:
    """Compute mean absolute SHAP importance for tree-based estimators safely."""
    try:
        import shap
        sub = X_sample.iloc[:min(max_rows, len(X_sample))]
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(sub, check_additivity=False)
        if isinstance(shap_vals, list):
            # Multiclass list: average abs across classes
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
        elif hasattr(shap_vals, "ndim") and shap_vals.ndim == 3:
            mean_abs = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(shap_vals).mean(axis=0)
        pairs = sorted(
            [{"feature": f, "mean_abs_shap": round(float(v), 5)} for f, v in zip(feature_names, mean_abs)],
            key=lambda x: x["mean_abs_shap"],
            reverse=True,
        )
        return pairs[:15]
    except Exception:
        return []
