"""Metrics that stay meaningful when only 0.17% of transactions are fraud."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def best_threshold(y_true, scores):
    """Return the probability cut-off with the highest F1 score."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # The last precision/recall pair has no threshold attached to it.
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1.argmax()])


def evaluate(y_true, scores, threshold):
    """Summarise performance at one threshold."""
    tn, fp, fn, tp = confusion_matrix(y_true, scores >= threshold).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 3),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 3),
        "precision": round(float(tp / max(tp + fp, 1)), 3),
        "recall": round(float(tp / (tp + fn)), 3),
        "frauds_caught": int(tp),
        "frauds_missed": int(fn),
        "false_alarms": int(fp),
        "correct_normal": int(tn),
    }
