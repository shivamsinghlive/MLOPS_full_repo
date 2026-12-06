"""Train, compare and package a classifier for the UCI Wine dataset.

Run from the ``backend`` folder::

    python train.py

What it does
------------
1. Loads the Wine dataset (178 wines, 13 chemical features, 3 cultivars).
2. Holds out a stratified 25% test split.
3. Compares four candidate pipelines with 5-fold stratified cross-validation.
4. Refits the best candidate on the full training split and evaluates it on the
   held-out test split (accuracy, macro-F1, confusion matrix, per-class report).
5. Computes model-agnostic permutation importance on the test split.
6. Saves ONE artifact, ``model/wine_model.joblib``, holding the fitted pipeline
   and a metadata dict (metrics, leaderboard, feature ranges, version...).
   The FastAPI service and the Streamlit "Model Insights" page read from it.
7. Writes ``../data/wine_batch_sample.csv`` (the labelled test split) so the
   Streamlit "Batch Prediction" page has a realistic file to upload.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "wine_model.joblib"
SAMPLE_CSV_PATH = BASE_DIR.parent / "data" / "wine_batch_sample.csv"

CLASS_NAMES = ["Cultivar 1", "Cultivar 2", "Cultivar 3"]
RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 5


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Return the Wine features (API-friendly column names) and integer labels."""
    wine = load_wine(as_frame=True)
    # "od280/od315_of_diluted_wines" -> "od280_od315_of_diluted_wines" (valid JSON/Python name)
    features = wine.data.rename(columns=lambda name: name.replace("/", "_"))
    return features, wine.target


def candidate_models() -> dict[str, Pipeline]:
    """Pipelines to compare. Scale-sensitive models get a StandardScaler first."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
        ),
        # SVC has no native probabilities: wrap it in Platt (sigmoid) calibration.
        "SVM (RBF kernel)": make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), ensemble=False),
        ),
        "k-Nearest Neighbors": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=7)
        ),
    }


def _json_safe(value):
    """Convert estimator params to something FastAPI can serialise."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    return repr(value)


def main() -> None:
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows | Features: {X.shape[1]}")

    # ---- 1. Model selection with stratified k-fold cross-validation ----------
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    leaderboard = []
    for name, pipeline in candidate_models().items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        leaderboard.append(
            {"model": name, "cv_accuracy_mean": float(scores.mean()), "cv_accuracy_std": float(scores.std())}
        )
    # Best mean accuracy wins; ties go to the more stable (lower std) model.
    leaderboard.sort(key=lambda row: (-row["cv_accuracy_mean"], row["cv_accuracy_std"]))
    best_name = leaderboard[0]["model"]
    for row in leaderboard:
        row["selected"] = row["model"] == best_name

    print(f"\n{CV_FOLDS}-fold CV leaderboard (training split):")
    for row in leaderboard:
        marker = "  <-- selected" if row["selected"] else ""
        print(f"  {row['model']:<22} {row['cv_accuracy_mean']:.4f} ± {row['cv_accuracy_std']:.4f}{marker}")

    # ---- 2. Refit the winner and evaluate on the untouched test split --------
    model = candidate_models()[best_name]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "log_loss": float(log_loss(y_test, y_proba)),
    }
    report = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    per_class = [
        {
            "class_name": name,
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in CLASS_NAMES
    ]

    # Log-loss based permutation importance: more sensitive than accuracy when
    # the model is near-perfect, and it works for every candidate model type.
    importance = permutation_importance(
        model, X_test, y_test, scoring="neg_log_loss", n_repeats=30, random_state=RANDOM_STATE
    )
    permutation = sorted(
        (
            {"feature": feature, "importance_mean": float(mean), "importance_std": float(std)}
            for feature, mean, std in zip(X.columns, importance.importances_mean, importance.importances_std)
        ),
        key=lambda row: row["importance_mean"],
        reverse=True,
    )

    trained_at = datetime.now(timezone.utc)
    final_estimator = model.steps[-1][1]
    metadata = {
        "model_name": best_name,
        "model_version": trained_at.strftime("%Y.%m.%d-%H%M%S"),
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "pipeline_steps": [step_name for step_name, _ in model.steps],
        # deep=True also exposes wrapped estimators' params (e.g. estimator__C)
        "hyperparameters": {
            k: _json_safe(v)
            for k, v in final_estimator.get_params(deep=True).items()
            if not hasattr(v, "get_params") and v != "deprecated"
        },
        "dataset": "UCI Wine (sklearn.datasets.load_wine)",
        "feature_names": list(X.columns),
        "class_names": CLASS_NAMES,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "leaderboard": leaderboard,
        "test_metrics": test_metrics,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "per_class_metrics": per_class,
        "permutation_importance": permutation,
        # Training-split ranges: the API flags inputs outside them (out-of-range guard).
        "feature_stats": {
            col: {
                "min": float(X_train[col].min()),
                "max": float(X_train[col].max()),
                "mean": float(X_train[col].mean()),
                "std": float(X_train[col].std()),
            }
            for col in X.columns
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, MODEL_PATH)

    sample = X_test.copy()
    sample["target"] = y_test
    SAMPLE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample.sort_index().to_csv(SAMPLE_CSV_PATH, index=False)

    print(
        f"\nSelected: {best_name} | test accuracy {test_metrics['accuracy']:.4f} | "
        f"macro-F1 {test_metrics['f1_macro']:.4f} | log-loss {test_metrics['log_loss']:.4f}"
    )
    print(f"Saved model bundle  -> {MODEL_PATH.relative_to(BASE_DIR.parent)}")
    print(f"Saved batch sample -> {SAMPLE_CSV_PATH.relative_to(BASE_DIR.parent)}")


if __name__ == "__main__":
    main()
