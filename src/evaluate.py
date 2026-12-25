"""Step 4: evaluate the trained models on the unseen test patients."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)

from config import (
    OUTPUT_DIR, PROCESSED_DATASET, TEST_PREDICTIONS, THRESHOLD_PATH,
)
from inference import ensemble_probabilities, get_device, load_models

CLASS_NAMES = ["Normal", "Abnormal"]


def plot_confusion_matrix(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
    )
    ax.set_title("ECG Arrhythmia Detection - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)


def plot_roc_curve(y_true, y_prob, roc_auc):
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(false_positive_rate, true_positive_rate,
            label=f"ROC-AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    ax.set_title("ROC Curve - ECG Arrhythmia Detection")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=300)


def main():
    device = get_device()
    print("Evaluation device:", device)

    data = np.load(PROCESSED_DATASET)
    y_true = data["y_test"]
    y_prob = ensemble_probabilities(
        load_models(device), data["X_test"], data["rr_test"], device
    )
    threshold = float(np.load(THRESHOLD_PATH))
    y_pred = (y_prob >= threshold).astype(np.int64)
    roc_auc = roc_auc_score(y_true, y_prob)

    print("\nFINAL TEST RESULTS")
    print("=" * 45)
    print(f"Threshold: {threshold:.4f}")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {average_precision_score(y_true, y_prob):.4f}\n")
    print(classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, zero_division=0
    ))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        TEST_PREDICTIONS, y_true=y_true, y_pred=y_pred, y_prob=y_prob
    )
    plot_confusion_matrix(y_true, y_pred)
    plot_roc_curve(y_true, y_prob, roc_auc)
    print("Predictions and plots saved to", OUTPUT_DIR)

    plt.show()


if __name__ == "__main__":
    main()
