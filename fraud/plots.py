"""Charts used in the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
)

IMAGES = Path("images")
COLORS = ["#eb6834", "#1baf7a", "#2a78d6"]

plt.rcParams.update(
    {"axes.spines.top": False, "axes.spines.right": False, "font.size": 11}
)


def _save(fig, name):
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_precision_recall(y_true, scores_by_model):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for color, (name, scores) in zip(COLORS, scores_by_model.items()):
        precision, recall, _ = precision_recall_curve(y_true, scores)
        area = average_precision_score(y_true, scores)
        ax.plot(recall, precision, color=color, lw=2, label=f"{name} ({area:.2f})")
    ax.set(
        xlabel="Recall: share of frauds caught",
        ylabel="Precision: share of alerts that are fraud",
        title="Cross-validated precision and recall",
        ylim=(0, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(title="Model (PR-AUC)", loc="lower left", frameon=False)
    _save(fig, "precision_recall.png")


def plot_confusion_matrix(y_true, predictions):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        display_labels=["Normal", "Fraud"],
        cmap="Blues",
        colorbar=False,
        # Cap the colour scale, otherwise the huge normal class hides the rest.
        im_kw={"vmax": 100},
        values_format=",d",
        ax=ax,
    )
    ax.set(title="Test set predictions", xlabel="Predicted", ylabel="Actual")
    ax.spines[:].set_visible(False)
    _save(fig, "confusion_matrix.png")


def plot_feature_importance(model, features):
    top = pd.Series(model.feature_importances_, index=features).nlargest(10)[::-1]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.barh(top.index, top, color=COLORS[2])
    ax.set(title="Top 10 features", xlabel="Importance")
    _save(fig, "feature_importance.png")
