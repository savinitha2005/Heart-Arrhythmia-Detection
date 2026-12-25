"""Detection recall for each abnormal beat category in the test set."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config import (
    ABNORMAL_CLASSES, OUTPUT_DIR, PROCESSED_DATASET, TEST_PREDICTIONS,
)

predictions = np.load(TEST_PREDICTIONS)
dataset = np.load(PROCESSED_DATASET)
symbols = dataset["test_symbols"]
y_pred = predictions["y_pred"]

if not np.array_equal(predictions["y_true"], dataset["y_test"]):
    raise SystemExit("Predictions are out of date. Run src/evaluate.py again.")

results = []
for category in sorted(ABNORMAL_CLASSES):
    predicted = y_pred[symbols == category]
    if len(predicted) == 0:
        continue
    detected = int(predicted.sum())
    results.append({
        "Category": category,
        "Total_Beats": len(predicted),
        "Detected": detected,
        "Missed": len(predicted) - detected,
        "Detection_Recall": detected / len(predicted),
    })

df = pd.DataFrame(results)
output_path = OUTPUT_DIR / "category_wise_results.csv"
df.to_csv(output_path, index=False)

print("CATEGORY-WISE ABNORMAL BEAT DETECTION")
print(df.to_string(index=False, float_format="%.4f"))
print("Saved:", output_path)
