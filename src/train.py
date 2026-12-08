"""Train the final churn model, evaluate it once on the held-out test set and save it.

Usage (from the project folder):
    python -m src.train
    python -m src.train --max-depth 5 --n-estimators 500     # try other settings in the viva

Steps
1. Stratified 80/20 train/test split (random_state=42), the same split as the notebook.
2. Decision threshold: 5-fold out-of-fold predictions on the TRAINING set, threshold that maximises F1.
3. Fit on the full training set, score the test set once, save the model and metrics.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, PROJECT_ROOT, load_data
from src.model import RANDOM_STATE, XGB_PARAMS, build_pipeline

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"


def f1_optimal_threshold(y_true, proba) -> float:
    """Threshold with the best F1 on the given predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.argmax(f1)])


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba), "pr_auc": average_precision_score(y_true, proba),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(overrides: dict | None = None, model_path: Path = MODEL_PATH, verbose: bool = True) -> dict:
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(build_pipeline(**overrides), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = f1_optimal_threshold(y_train, oof)

    pipeline = build_pipeline(**overrides).fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "rows": {"train": len(X_train), "test": len(X_test), "train_churn_rate": round(float(y_train.mean()), 4)},
        "cv_roc_auc_out_of_fold": roc_auc_score(y_train, oof),
        "test_at_0.5": evaluate(y_test, proba, 0.5),
        "test_at_tuned_threshold": evaluate(y_test, proba, threshold),
        "params": {**XGB_PARAMS, **overrides},
    }

    # Allowed values for every categorical column, taken from the training data.
    # The demo and predict.py use them to reject inputs the model has never seen.
    categories = {c: sorted(X_train[c].astype(str).unique()) for c in CATEGORICAL_FEATURES}
    ranges = {c: [float(X_train[c].min()), float(X_train[c].max())] for c in NUMERIC_FEATURES if c != "TotalCharges"}
    bundle = {"pipeline": pipeline, "threshold": threshold, "features": FEATURES,
              "categories": categories, "ranges": ranges, "metrics": metrics}

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    with open(model_path.with_name("metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    if verbose:
        t5, tt = metrics["test_at_0.5"], metrics["test_at_tuned_threshold"]
        print(f"Train {len(X_train)} rows | test {len(X_test)} rows | churn rate {y_train.mean():.1%}")
        print(f"Out-of-fold CV ROC-AUC (train): {metrics['cv_roc_auc_out_of_fold']:.3f}")
        print(f"Decision threshold (best F1 on out-of-fold predictions): {threshold:.3f}")
        print(f"TEST  ROC-AUC {t5['roc_auc']:.3f} | PR-AUC {t5['pr_auc']:.3f}")
        print(f"TEST  at 0.5     : precision {t5['precision']:.3f} recall {t5['recall']:.3f} F1 {t5['f1']:.3f}")
        print(f"TEST  at {threshold:.3f}   : precision {tt['precision']:.3f} recall {tt['recall']:.3f} F1 {tt['f1']:.3f}")
        print(f"Saved model to {model_path.relative_to(PROJECT_ROOT) if model_path.is_relative_to(PROJECT_ROOT) else model_path}")
    return bundle


def main():
    p = argparse.ArgumentParser(description="Train the churn model. Options override the tuned XGBoost settings.")
    p.add_argument("--n-estimators", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--max-depth", type=int)
    p.add_argument("--scale-pos-weight", type=float)
    a = p.parse_args()
    train({"n_estimators": a.n_estimators, "learning_rate": a.learning_rate,
           "max_depth": a.max_depth, "scale_pos_weight": a.scale_pos_weight})


if __name__ == "__main__":
    main()
