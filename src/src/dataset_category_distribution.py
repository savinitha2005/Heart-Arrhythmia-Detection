"""Beat categories in the training and test splits."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from collections import Counter

import pandas as pd

from config import (
    ABNORMAL_CLASSES, NORMAL_CLASSES, OUTPUT_DIR, TEST_RECORDS, TRAIN_RECORDS,
)
from ecg_data import count_labelled_beats

# There is no fixed validation split: train.py cross-validates over all
# training patients.
results = []
for split, records in {"Training": TRAIN_RECORDS, "Testing": TEST_RECORDS}.items():
    counts = sum((count_labelled_beats(r) for r in records), Counter())
    for symbol in sorted(NORMAL_CLASSES | ABNORMAL_CLASSES):
        results.append(
            {"Split": split, "Category": symbol, "Count": counts[symbol]}
        )

df = pd.DataFrame(results)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "dataset_category_distribution.csv"
df.to_csv(output_path, index=False)

print(df.pivot(index="Category", columns="Split", values="Count"))
print("Saved:", output_path)
