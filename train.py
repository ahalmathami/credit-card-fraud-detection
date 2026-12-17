"""Compare the models, pick the best one and test it once on unseen data.

Usage: python train.py
"""

import json
from pathlib import Path

import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from fraud.data import FEATURES, SEED, load_transactions, split
from fraud.evaluation import best_threshold, evaluate
from fraud.models import build_models
from fraud.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_precision_recall,
)

MODEL_PATH = Path("models/fraud_model.joblib")


def main():
    X_train, X_test, y_train, y_test = split(load_transactions())
    print(f"Training: {len(X_train):,} transactions, {y_train.sum()} frauds")
    print(f"Testing:  {len(X_test):,} transactions, {y_test.sum()} frauds\n")

    # Compare models and choose the threshold with cross-validation on the
    # training data only. The test set is not used for any decision.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models, cv_scores, cv_results = build_models(), {}, {}
    for name, model in models.items():
        scores = cross_val_predict(
            model, X_train, y_train, cv=folds, method="predict_proba"
        )[:, 1]
        cv_scores[name] = scores
        cv_results[name] = evaluate(y_train, scores, best_threshold(y_train, scores))
        print(f"{name:<32} PR-AUC {cv_results[name]['pr_auc']:.3f}")

    best = max(cv_results, key=lambda name: cv_results[name]["pr_auc"])
    threshold = best_threshold(y_train, cv_scores[best])
    model = models[best].fit(X_train, y_train)
    test_scores = model.predict_proba(X_test)[:, 1]
    test_result = evaluate(y_test, test_scores, threshold)

    print(f"\nBest model: {best}")
    for metric, value in test_result.items():
        print(f"  {metric:<15} {value}")

    plot_precision_recall(y_train, cv_scores)
    plot_confusion_matrix(y_test, (test_scores >= threshold).astype(int))
    if hasattr(model, "feature_importances_"):
        plot_feature_importance(model, FEATURES)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, MODEL_PATH, compress=3)
    results = {"best_model": best, "cross_validation": cv_results, "test": test_result}
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
