"""Step 1: build data/processed/ecg_dataset.npz from the raw records."""

import numpy as np

from config import PROCESSED_DATASET, SVDB_DIR, TEST_RECORDS, TRAIN_RECORDS
from ecg_data import load_record, load_svdb_record


def build_split(name, record_ids, load=load_record):
    parts = []
    patient_ids = []

    for record_id in record_ids:
        print(f"Processing record {record_id}...")
        part = load(record_id)
        parts.append(part)
        patient_ids.extend([record_id] * len(part[2]))

    X, rr, y, symbols = (np.concatenate(arrays) for arrays in zip(*parts))

    return {
        f"X_{name}": X,
        f"rr_{name}": rr,
        f"y_{name}": y,
        f"{name}_symbols": symbols,
        f"{name}_patient_ids": np.array(patient_ids),
        f"{name}_records": np.array(record_ids),
    }


def main():
    dataset = {
        **build_split("train", TRAIN_RECORDS),
        **build_split("test", TEST_RECORDS),
        # Extra training patients from the Supraventricular database
        **build_split(
            "extra", (SVDB_DIR / "RECORDS").read_text().split(),
            load=load_svdb_record,
        ),
    }

    PROCESSED_DATASET.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_DATASET, **dataset)

    print("\nPREPROCESSING COMPLETED")
    print("-----------------------")
    for name in ("train", "test", "extra"):
        y = dataset[f"y_{name}"]
        print(
            f"{name}: {len(y)} beats "
            f"({np.sum(y == 0)} normal, {np.sum(y == 1)} abnormal), "
            f"shape {dataset[f'X_{name}'].shape}"
        )
    print("Saved:", PROCESSED_DATASET)


if __name__ == "__main__":
    main()
