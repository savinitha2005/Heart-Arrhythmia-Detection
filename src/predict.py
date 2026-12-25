"""Find abnormal heartbeats in a raw ECG recording. No markers are needed.

    python src/predict.py data/mitdb/100
    python src/predict.py my_ecg.csv --rate 250 --lead II

The input is a WFDB record (path without extension) or a CSV file with one
column per lead. The recording must be long enough to learn the patient's
typical heartbeat; several minutes or more is best. Lead II or MLII works
best, because the model was trained on MLII.

This is a research tool, not a medical device.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from config import OUTPUT_DIR, SAMPLING_RATE, THRESHOLD_PATH
from ecg_data import beat_inputs, resample
from heartbeat_detection import detect_heartbeats, likely_double_counting
from inference import ensemble_probabilities, get_device, load_models

PREFERRED_LEADS = ["MLII", "II"]
MIN_HEARTBEATS = 30
MIN_SECONDS = 10
SHORT_RECORDING_MINUTES = 5
PLAUSIBLE_HEART_RATE = (35, 180)


class RecordingError(ValueError):
    """The recording cannot be analyzed; the message says why."""


def read_leads(path, rate=None):
    """Return ({lead name: signal}, sampling rate)."""
    if Path(path).suffix.lower() == ".csv":
        if not rate:
            raise RecordingError(
                "A CSV file needs its sampling rate, e.g. --rate 360"
            )
        try:
            table = pd.read_csv(path).select_dtypes("number")
        except (ValueError, UnicodeDecodeError) as error:
            raise RecordingError(f"The CSV file cannot be read: {error}")
        if table.empty:
            raise RecordingError("The CSV file has no numeric columns.")
        return {str(n): table[n].to_numpy(np.float64) for n in table}, rate

    try:
        record = wfdb.rdrecord(str(path))
    except (OSError, ValueError, IndexError) as error:
        raise RecordingError(f"The recording cannot be read: {error}")
    if record.p_signal is None:
        raise RecordingError("The recording contains no signal.")
    return dict(zip(record.sig_name, record.p_signal.T)), record.fs


def default_lead(names):
    """The lead closest to what the model was trained on."""
    return next((n for n in PREFERRED_LEADS if n in names), list(names)[0])


def prepare_signal(signal, rate):
    """Bridge gaps and bring the signal to SAMPLING_RATE."""
    # Gaps would otherwise break the filters
    signal = pd.Series(signal).replace([np.inf, -np.inf], np.nan)
    signal = signal.interpolate(limit_direction="both").to_numpy()
    if len(signal) == 0 or np.isnan(signal).any():
        raise RecordingError("This lead contains no signal.")
    # The rate may be a decimal number, but resampling needs a whole one
    if rate != int(rate):
        raise RecordingError("The sampling rate must be a whole number.")
    return resample(signal, np.array([0]), int(rate))[0]


def analyze(signal, models, device):
    """Return (R-peak positions, probability abnormal) at SAMPLING_RATE."""
    beats = (
        detect_heartbeats(signal)
        if len(signal) >= MIN_SECONDS * SAMPLING_RATE else np.array([], int)
    )
    if len(beats) < MIN_HEARTBEATS:
        raise RecordingError(
            f"Only {len(beats)} heartbeats found; at least {MIN_HEARTBEATS} "
            "are needed. Check the lead and the sampling rate, or use a "
            "longer recording."
        )
    X, rr, kept = beat_inputs(signal, beats, np.ones(len(beats), dtype=bool))
    return beats[kept], ensemble_probabilities(models, X, rr, device)


def heart_rate(beats):
    return 60 * SAMPLING_RATE / np.median(np.diff(beats))


def reliability_warnings(beats, signal, lead):
    """Reasons not to trust the result, in plain words."""
    warnings = []
    if likely_double_counting(beats, signal):
        warnings.append(
            "Some heartbeats may have been counted twice. Many detections "
            "follow closely after another one, which happens when the T-wave "
            "is mistaken for a heartbeat. Frequent early beats can look the "
            "same, so check the marks on the ECG before using these results."
        )
    rate = heart_rate(beats)
    if not PLAUSIBLE_HEART_RATE[0] <= rate <= PLAUSIBLE_HEART_RATE[1]:
        warnings.append(
            f"The typical heart rate of {rate:.0f}/min is unusual. The "
            "sampling rate may be wrong, or heartbeats were not found "
            "correctly."
        )
    if len(signal) < SHORT_RECORDING_MINUTES * 60 * SAMPLING_RATE:
        warnings.append(
            "The recording is short, so the patient's typical heartbeat may "
            "not be reliable."
        )
    if lead not in PREFERRED_LEADS:
        warnings.append(
            f"The model was trained on lead MLII. Results for {lead} may be "
            "less accurate."
        )
    return warnings


def results_table(beats, probability, threshold):
    return pd.DataFrame({
        "Time_Seconds": np.round(beats / SAMPLING_RATE, 3),
        "Probability_Abnormal": np.round(probability, 4),
        "Abnormal": probability >= threshold,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recording", help="WFDB record or CSV file")
    parser.add_argument("--lead", help="lead to use (default: MLII or II)")
    parser.add_argument("--rate", type=int, help="CSV sampling rate in Hz")
    args = parser.parse_args()

    device = get_device()
    try:
        leads, rate = read_leads(args.recording, args.rate)
        lead = args.lead or default_lead(leads)
        if lead not in leads:
            raise RecordingError(
                f"Lead {lead} not found. Available: {', '.join(leads)}"
            )
        signal = prepare_signal(leads[lead], rate)
        beats, probability = analyze(signal, load_models(device), device)
    except RecordingError as error:
        raise SystemExit(f"Error: {error}")

    results = results_table(beats, probability, float(np.load(THRESHOLD_PATH)))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{Path(args.recording).stem}_heartbeats.csv"
    results.to_csv(output_path, index=False)

    abnormal = results["Abnormal"]
    print(f"Lead {lead}, {len(signal) / SAMPLING_RATE / 60:.1f} minutes")
    print(f"Heartbeats found: {len(beats)} "
          f"(typical rate {heart_rate(beats):.0f}/min)")
    print(f"Flagged as abnormal: {abnormal.sum()} ({abnormal.mean():.1%})")
    for warning in reliability_warnings(beats, signal, lead):
        print("WARNING:", warning)
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
