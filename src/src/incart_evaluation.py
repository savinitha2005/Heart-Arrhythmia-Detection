"""Test the trained models on a separate database (St Petersburg INCART).

The models and the threshold are used exactly as they came from training.
Nothing is tuned on INCART, so this shows how they do on new patients and
different equipment.

Data: https://physionet.org/content/incartdb/1.0.0/ in data/incartdb
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import wfdb
from sklearn.metrics import average_precision_score, roc_auc_score

from config import OUTPUT_DIR, PROJECT_ROOT, THRESHOLD_PATH
from ecg_data import make_inputs, resample
from inference import ensemble_probabilities, get_device, load_models

INCART_DIR = PROJECT_ROOT / "data" / "incartdb"
INCART_LEAD = "II"  # the closest match to MLII
BOOTSTRAP_ROUNDS = 1000


def read_incart_record(record_id):
    """Return (patient, signal, samples, symbols), resampled to 360 Hz."""
    path = str(INCART_DIR / record_id)
    header = wfdb.rdheader(path)
    channel = header.sig_name.index(INCART_LEAD)
    signal = wfdb.rdrecord(path, channels=[channel]).p_signal[:, 0]
    annotation = wfdb.rdann(path, "atr")
    signal, samples = resample(signal, annotation.sample, header.fs)

    # Several records can come from one patient, e.g. "patient 1"
    patient = next(
        int(comment.split()[-1]) for comment in header.comments
        if comment.strip().startswith("patient")
    )
    return patient, signal, samples, np.array(annotation.symbol)


def load_incart_record(record_id):
    """Return (patient, inputs) using the expert markers."""
    patient, *recording = read_incart_record(record_id)
    return patient, make_inputs(*recording)


def metrics(tp, fp, fn, tn):
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "Recall": tp / (tp + fn),
            "Precision": tp / (tp + fp),
            "F1_Score": 2 * tp / (2 * tp + fp + fn),
            "Specificity": tn / (tn + fp),
            "Accuracy": (tp + tn) / (tp + fp + fn + tn),
        }


def main():
    record_ids = (INCART_DIR / "RECORDS").read_text().split()
    with ProcessPoolExecutor(max_workers=6) as executor:
        loaded = list(executor.map(load_incart_record, record_ids))

    X, rr, y, symbols = (
        np.concatenate(arrays) for arrays in zip(*(item[1] for item in loaded))
    )
    sizes = [len(item[1][2]) for item in loaded]
    records = np.repeat(record_ids, sizes)
    patients = np.repeat([item[0] for item in loaded], sizes)

    device = get_device()
    y_prob = ensemble_probabilities(load_models(device), X, rr, device)
    threshold = float(np.load(THRESHOLD_PATH))
    y_pred = (y_prob >= threshold).astype(np.int64)

    counts = pd.DataFrame({
        "Record": records,
        "Patient": patients,
        "Detected_Abnormal": (y == 1) & (y_pred == 1),
        "False_Abnormal": (y == 0) & (y_pred == 1),
        "Missed_Abnormal": (y == 1) & (y_pred == 0),
        "True_Normal": (y == 0) & (y_pred == 0),
    })
    columns = list(counts.columns[2:])

    # Beats of one patient are alike, so the uncertainty comes from
    # resampling whole patients
    per_patient = counts.groupby("Patient")[columns].sum()
    rng = np.random.default_rng(42)
    draws = rng.integers(
        len(per_patient), size=(BOOTSTRAP_ROUNDS, len(per_patient))
    )
    resampled = metrics(*per_patient.to_numpy()[draws].sum(axis=1).T)

    print("INCART TEST RESULTS")
    print("=" * 45)
    print(f"{len(record_ids)} records, {len(per_patient)} patients, "
          f"{len(y)} beats ({y.sum()} abnormal)")
    print(f"Threshold: {threshold:.4f} (from validation)")
    for name, value in metrics(*per_patient.sum()).items():
        low, high = np.nanpercentile(resampled[name], [2.5, 97.5])
        print(f"{name:<12} {value:.4f}  (95% CI {low:.3f} to {high:.3f})")
    print(f"ROC-AUC      {roc_auc_score(y, y_prob):.4f}")
    print(f"PR-AUC       {average_precision_score(y, y_prob):.4f}")

    categories = (
        pd.DataFrame({"Category": symbols[y == 1], "Detected": y_pred[y == 1]})
        .groupby("Category")["Detected"].agg(["size", "sum", "mean"])
        .set_axis(["Total_Beats", "Detected", "Detection_Recall"], axis=1)
    )
    print("\n" + categories.to_string(float_format="%.4f"))

    per_record = counts.groupby(["Record", "Patient"])[columns].sum()
    per_record = per_record.assign(**metrics(*per_record.to_numpy().T))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    categories.to_csv(OUTPUT_DIR / "incart_category_results.csv")
    per_record.to_csv(OUTPUT_DIR / "incart_record_results.csv")
    np.savez_compressed(
        OUTPUT_DIR / "incart_predictions.npz",
        y_true=y, y_pred=y_pred, y_prob=y_prob,
        records=records, patients=patients, symbols=symbols,
    )
    print("\nSaved: incart_*.csv and incart_predictions.npz in", OUTPUT_DIR)


if __name__ == "__main__":
    main()
