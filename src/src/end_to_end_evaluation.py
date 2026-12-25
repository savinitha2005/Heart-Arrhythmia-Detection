"""Test the whole chain on raw ECGs: heartbeat detection, then the model.

Expert markers are used only to score the result. An abnormal beat that the
detector misses counts as missed, and a flagged detection that is not a real
heartbeat counts as a false alarm.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR.parent), str(SCRIPT_DIR)]

import numpy as np
import pandas as pd

from config import (
    BEAT_SYMBOLS, OUTPUT_DIR, SAMPLING_RATE, TEST_RECORDS, THRESHOLD_PATH,
)
from ecg_data import LABELS, beat_inputs, read_record
from heartbeat_detection import detect_heartbeats, match_beats
from incart_evaluation import INCART_DIR, read_incart_record
from inference import ensemble_probabilities, get_device, load_models


def prepare(task):
    """Run detection on one record and pair the result with the experts'."""
    database, record_id = task
    if database == "INCART":
        _, signal, samples, symbols = read_incart_record(record_id)
    else:
        signal, samples, symbols = read_record(record_id)

    is_beat = np.isin(symbols, list(BEAT_SYMBOLS))
    flutter = samples[symbols == "!"]
    expert, symbols = samples[is_beat], symbols[is_beat]
    labels = np.array([LABELS.get(symbol, -1) for symbol in symbols])

    detected = detect_heartbeats(signal)
    X, rr, kept = beat_inputs(
        signal, detected, np.ones(len(detected), dtype=bool)
    )
    pairs = match_beats(expert, detected)

    # Label of the expert beat behind each detection; 0 (not abnormal) for
    # detections that are not a heartbeat, -1 where there is no fair label
    truth = np.zeros(len(detected), dtype=np.int64)
    truth[pairs[:, 1]] = labels[pairs[:, 0]]
    extra = np.ones(len(detected), dtype=bool)
    extra[pairs[:, 1]] = False
    if len(flutter):
        near = np.abs(detected[:, None] - flutter).min(axis=1)
        in_flutter = extra & (near <= SAMPLING_RATE / 2)
        truth[in_flutter] = -1
        extra &= ~in_flutter

    return {
        "Database": database,
        "Record": record_id,
        "X": X, "rr": rr, "truth": truth[kept], "extra": extra[kept],
        "Expert_Beats": len(expert),
        "Found_Beats": len(pairs),
        "Extra_Detections": int(extra.sum()),
        "Abnormal_Beats": int(np.sum(labels == 1)),
    }


def score(record, probability, threshold):
    """Replace the arrays of one record with counts."""
    flagged = probability >= threshold
    truth, extra = record["truth"], record["extra"]
    row = {k: v for k, v in record.items()
           if k not in ("X", "rr", "truth", "extra")}
    row["Caught_Abnormal"] = int(np.sum(flagged & (truth == 1)))
    row["False_Alarms"] = int(np.sum(flagged & (truth == 0)))
    row["False_Alarms_Not_A_Beat"] = int(np.sum(flagged & extra))
    return row


def print_summary(name, rows):
    total = rows.drop(columns=["Database", "Record"]).sum()
    caught, false = total["Caught_Abnormal"], total["False_Alarms"]
    recall = caught / total["Abnormal_Beats"]
    precision = caught / (caught + false)
    found = total["Found_Beats"]

    print(f"\n{name}: {len(rows)} raw recordings")
    print("=" * 45)
    print(f"Heartbeats found:     {found / total['Expert_Beats']:.2%} "
          f"of {total['Expert_Beats']}")
    print(f"Detections correct:   "
          f"{found / (found + total['Extra_Detections']):.2%}")
    print(f"Abnormal recall:      {recall:.4f}")
    print(f"Abnormal precision:   {precision:.4f}")
    print(f"F1-score:             "
          f"{2 * precision * recall / (precision + recall):.4f}")
    print(f"Missed abnormal:      {total['Abnormal_Beats'] - caught}")
    print(f"False alarms:         {false} "
          f"({total['False_Alarms_Not_A_Beat']} not a heartbeat)")


def main():
    tasks = [("MIT-BIH test", record_id) for record_id in TEST_RECORDS]
    if INCART_DIR.exists():
        tasks += [("INCART", record_id)
                  for record_id in (INCART_DIR / "RECORDS").read_text().split()]

    with ProcessPoolExecutor(max_workers=6) as executor:
        records = list(executor.map(prepare, tasks))

    device = get_device()
    models = load_models(device)
    threshold = float(np.load(THRESHOLD_PATH))
    rows = pd.DataFrame([
        score(r, ensemble_probabilities(models, r["X"], r["rr"], device),
              threshold)
        for r in records
    ])

    for name, group in rows.groupby("Database", sort=False):
        print_summary(name, group)

    output_path = OUTPUT_DIR / "end_to_end_results.csv"
    rows.to_csv(output_path, index=False)
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
