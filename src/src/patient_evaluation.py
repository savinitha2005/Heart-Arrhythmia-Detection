"""Test metrics for each patient."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from config import OUTPUT_DIR, PROCESSED_DATASET, TEST_PREDICTIONS

predictions = np.load(TEST_PREDICTIONS)
dataset = np.load(PROCESSED_DATASET)
y_true = predictions["y_true"]
y_pred = predictions["y_pred"]
y_prob = predictions["y_prob"]
patient_ids = dataset["test_patient_ids"]

if not np.array_equal(y_true, dataset["y_test"]):
    raise SystemExit("Predictions are out of date. Run src/evaluate.py again.")


def ratio(numerator, denominator):
    """Undefined metrics (e.g. recall with no abnormal beats) are NaN, not 0."""
    return numerator / denominator if denominator else np.nan


results = []
for patient in np.unique(patient_ids):
    mask = patient_ids == patient
    actual = y_true[mask]
    tn, fp, fn, tp = confusion_matrix(
        actual, y_pred[mask], labels=[0, 1]
    ).ravel()

    results.append({
        "Patient": patient,
        "Samples": len(actual),
        "Accuracy": (tp + tn) / len(actual),
        "Precision": ratio(tp, tp + fp),
        "Recall": ratio(tp, tp + fn),
        "F1_Score": ratio(2 * tp, 2 * tp + fp + fn),
        "Specificity": ratio(tn, tn + fp),
        "ROC_AUC": (
            roc_auc_score(actual, y_prob[mask])
            if len(np.unique(actual)) == 2 else np.nan
        ),
        "True_Normal": tn,
        "False_Abnormal": fp,
        "Missed_Abnormal": fn,
        "Detected_Abnormal": tp,
    })

df = pd.DataFrame(results)
output_path = OUTPUT_DIR / "patient_wise_results.csv"
df.to_csv(output_path, index=False)

print("PATIENT-WISE ECG EVALUATION")
print(df.to_string(index=False, float_format="%.4f"))
print("Saved:", output_path)
