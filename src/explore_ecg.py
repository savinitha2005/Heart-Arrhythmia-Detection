"""Plot the first 10 seconds of a record with its heartbeat annotations."""

import matplotlib.pyplot as plt
import numpy as np
import wfdb

from config import BEAT_SYMBOLS, DATA_DIR, LEAD, OUTPUT_DIR

RECORD_ID = "100"
DURATION_SECONDS = 10


def main():
    path = str(DATA_DIR / RECORD_ID)
    record = wfdb.rdrecord(path)
    annotation = wfdb.rdann(path, "atr")
    signal = record.p_signal[:, record.sig_name.index(LEAD)]

    # Annotations also mark rhythm changes and noise; keep only heartbeats
    is_beat = np.isin(annotation.symbol, list(BEAT_SYMBOLS))
    beats = annotation.sample[is_beat]

    print("Record ID:", record.record_name)
    print("Sampling rate:", record.fs, "Hz")
    print("Signal length:", len(signal))
    print("ECG lead:", LEAD)
    print("Heartbeats:", len(beats))
    print("Annotation symbols:", sorted(set(annotation.symbol)))

    length = int(DURATION_SECONDS * record.fs)
    beats = beats[beats < length]

    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(np.arange(length) / record.fs, signal[:length],
            label="ECG Signal", linewidth=1)
    ax.scatter(beats / record.fs, signal[beats],
               color="red", s=25, zorder=3, label="Heartbeat")
    ax.set_title(f"MIT-BIH ECG Recording - Record {RECORD_ID}")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"ecg_record_{RECORD_ID}.png"
    fig.savefig(output_path, dpi=150)
    print("Saved:", output_path)
    plt.show()


if __name__ == "__main__":
    main()
