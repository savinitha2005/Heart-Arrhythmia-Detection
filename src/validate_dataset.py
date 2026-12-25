"""Step 1b: check the processed dataset. Stops with an error on a problem."""

import numpy as np

from config import BEAT_LENGTH, PROCESSED_DATASET


def check(condition, description):
    if not condition:
        raise SystemExit(f"FAILED: {description}")
    print(f"OK: {description}")


def main():
    data = np.load(PROCESSED_DATASET)

    for name in ("train", "test", "extra"):
        X, rr, y = data[f"X_{name}"], data[f"rr_{name}"], data[f"y_{name}"]
        patients = data[f"{name}_patient_ids"]

        print(f"\n{name.upper()}: {X.shape}, "
              f"{np.sum(y == 0)} normal, {np.sum(y == 1)} abnormal")
        check(X.shape[-1] == BEAT_LENGTH, f"heartbeat length is {BEAT_LENGTH}")
        check(len(X) == len(rr) == len(y) == len(patients)
              == len(data[f"{name}_symbols"]), "all arrays are aligned")
        check(np.isfinite(X).all() and np.isfinite(rr).all(),
              "no NaN or infinite values")
        check(set(np.unique(y)) == {0, 1}, "both classes are present")
        check(set(patients) == set(data[f"{name}_records"]),
              "every record contributed beats")

    print()
    training = set(data["train_patient_ids"]) | set(data["extra_patient_ids"])
    check(not training & set(data["test_patient_ids"]),
          "no test record is used for training")


if __name__ == "__main__":
    main()
