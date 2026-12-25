"""Beat categories in each training record."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import ABNORMAL_CLASSES, NORMAL_CLASSES, OUTPUT_DIR, TRAIN_RECORDS
from ecg_data import count_labelled_beats

results = []
for record_id in TRAIN_RECORDS:
    counts = count_labelled_beats(record_id)
    results.append({
        "Patient": record_id,
        "Normal": sum(counts[s] for s in NORMAL_CLASSES),
        "Abnormal": sum(counts[s] for s in ABNORMAL_CLASSES),
        **{s: counts[s] for s in sorted(NORMAL_CLASSES | ABNORMAL_CLASSES)},
    })

df = pd.DataFrame(results)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "training_record_distribution.csv"
df.to_csv(output_path, index=False)

print(df.to_string(index=False))
print("Saved:", output_path)
