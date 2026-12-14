"""Train, evaluate, and persist calibrated probability models."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import (
    brier_score_loss, log_loss, roc_auc_score, accuracy_score
)

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Weighted absolute gap between mean confidence and observed frequency."""
    y = np.asarray(y_true)
    p = np.asarray(probabilities)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(p, bins[1:-1], right=False)
    ece = 0.0
    for idx in range(n_bins):
        mask = bin_ids == idx
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)

def build_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    }

def run_experiment(method="sigmoid"):
    dataset = load_breast_cancer(as_frame=True)
    X, y = dataset.data, dataset.target
    # 20% untouched test set. Calibration is performed only within training data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    results, fitted = [], {}
    raw_probabilities, calibrated_probabilities = {}, {}

    for name, estimator in build_models().items():
        estimator.fit(X_train, y_train)
        raw = estimator.predict_proba(X_test)[:, 1]
        calibrated = CalibratedClassifierCV(
            estimator=build_models()[name], method=method, cv=5
        )
        calibrated.fit(X_train, y_train)
        cal = calibrated.predict_proba(X_test)[:, 1]

        raw_probabilities[name] = raw
        calibrated_probabilities[name] = cal
        fitted[name] = calibrated

        for version, probs in [("Uncalibrated", raw), (f"Calibrated ({method})", cal)]:
            results.append({
                "Model": name, "Version": version,
                "Brier Score": brier_score_loss(y_test, probs),
                "Log Loss": log_loss(y_test, probs, labels=[0, 1]),
                "ECE": expected_calibration_error(y_test, probs),
                "ROC AUC": roc_auc_score(y_test, probs),
                "Accuracy @ 0.5": accuracy_score(y_test, probs >= 0.5)
            })

    metrics = pd.DataFrame(results)
    metrics.to_csv(ARTIFACTS / "metrics.csv", index=False)
    joblib.dump(fitted, ARTIFACTS / "calibrated_models.joblib")
    with open(ARTIFACTS / "experiment_info.json", "w") as f:
        json.dump({
            "dataset": "Wisconsin Diagnostic Breast Cancer (scikit-learn)",
            "positive_class": "malignant (target=0)" if False else "class 1 (malignant label mapping shown in app)",
            "calibration_method": method,
            "test_rows": len(y_test),
            "features": list(X.columns)
        }, f, indent=2)

    # Calibration reliability diagrams
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, build_models().keys()):
        CalibrationDisplay.from_predictions(
            y_test, raw_probabilities[name], n_bins=10,
            strategy="quantile", name="Uncalibrated", ax=ax
        )
        CalibrationDisplay.from_predictions(
            y_test, calibrated_probabilities[name], n_bins=10,
            strategy="quantile", name=f"Calibrated ({method})", ax=ax
        )
        ax.set_title(name)
    fig.suptitle("Reliability diagrams: predicted probability vs observed frequency")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "reliability_diagrams.png", dpi=160)
    plt.close(fig)

    # Compare distributions of predicted probabilities.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, name in enumerate(build_models().keys()):
        axes[row, 0].hist(raw_probabilities[name], bins=20, range=(0, 1), alpha=.8)
        axes[row, 0].set_title(f"{name}: uncalibrated")
        axes[row, 1].hist(calibrated_probabilities[name], bins=20, range=(0, 1), alpha=.8)
        axes[row, 1].set_title(f"{name}: calibrated ({method})")
        for ax in axes[row]:
            ax.set_xlabel("Predicted probability of class 1")
            ax.set_ylabel("Number of test samples")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "probability_comparison.png", dpi=160)
    plt.close(fig)

    return metrics, fitted, X_test, y_test, calibrated_probabilities

if __name__ == "__main__":
    metrics, *_ = run_experiment()
    print(metrics.to_string(index=False))
    print("\nSaved metrics, plots, and calibrated models in ./artifacts")
