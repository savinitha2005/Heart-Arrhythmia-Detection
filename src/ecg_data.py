"""Reading MIT-BIH records and turning them into model inputs."""

from collections import Counter

import numpy as np
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt

from config import (
    ABNORMAL_CLASSES, AFTER, BEAT_SYMBOLS, BEFORE, DATA_DIR,
    DOWNSAMPLE, LEAD, NORMAL_CLASSES, SAMPLING_RATE, SVDB_DIR, SVDB_LEAD,
)

LABELS = {
    **{symbol: 0 for symbol in NORMAL_CLASSES},
    **{symbol: 1 for symbol in ABNORMAL_CLASSES},
}

RR_FEATURE_NAMES = [
    "previous RR / local RR",
    "next RR / local RR",
    "previous RR / record RR",
    "next RR / record RR",
    "previous RR / next RR",
]
LOCAL_RR_BEATS = 10

# Half-width (100 ms) of the window searched for the R-peak
PEAK_SEARCH = 36


def labelled_beats(samples, symbols, signal_length):
    """Mask of beats that have a label and a complete window in the signal."""
    return (
        np.isin(symbols, list(LABELS))
        & (samples >= BEFORE)
        & (samples + AFTER <= signal_length)
    )


def count_labelled_beats(record_id):
    """Count the usable beats of each category without loading the signal."""
    path = str(DATA_DIR / record_id)
    annotation = wfdb.rdann(path, "atr")
    symbols = np.array(annotation.symbol)
    signal_length = wfdb.rdheader(path).sig_len
    mask = labelled_beats(annotation.sample, symbols, signal_length)
    return Counter(symbols[mask].tolist())


def rr_features(samples):
    """Beat-to-beat timing, as log ratios so heart rate itself cancels out."""
    rr = np.diff(samples).astype(np.float64)
    record_rr = np.median(rr)

    previous_rr = np.concatenate([[record_rr], rr])
    next_rr = np.concatenate([rr, [record_rr]])

    # Median of the RR intervals leading up to each beat, itself excluded
    local_rr = np.array([
        np.median(previous_rr[max(0, i - LOCAL_RR_BEATS):i]) if i else record_rr
        for i in range(len(samples))
    ])

    ratios = np.stack([
        previous_rr / local_rr,
        next_rr / local_rr,
        previous_rr / record_rr,
        next_rr / record_rr,
        previous_rr / next_rr,
    ], axis=1)

    return np.clip(np.log(ratios), -2, 2).astype(np.float32)


def bandpass(signal, sampling_rate):
    """Remove baseline wander and high-frequency noise."""
    band = butter(3, [0.5, 40], btype="bandpass", fs=sampling_rate, output="sos")
    return sosfiltfilt(band, signal)


def resample(signal, samples, sampling_rate):
    """Bring a signal and its annotation positions to SAMPLING_RATE."""
    signal = resample_poly(signal, SAMPLING_RATE, sampling_rate)
    samples = np.round(samples * SAMPLING_RATE / sampling_rate).astype(np.int64)
    return signal, samples


def peak_offset(signal, samples, symbols):
    """Typical distance from the annotation to the R-peak of normal beats."""
    usable = (
        np.isin(symbols, list(NORMAL_CLASSES))
        & labelled_beats(samples, symbols, len(signal))
    )
    windows = samples[usable][:, None] + np.arange(-PEAK_SEARCH, PEAK_SEARCH + 1)
    peaks = np.abs(bandpass(signal, SAMPLING_RATE)[windows]).argmax(axis=1)
    return int(np.median(peaks - PEAK_SEARCH))


def beat_inputs(signal, samples, usable):
    """Return (beats, rr, kept) for the usable heartbeats of one recording.

    The signal must be at 360 Hz, the rate the model was trained on. samples
    holds every heartbeat, because timing depends on all of them; usable marks
    those to return. kept holds the indices of the returned heartbeats.

    Each beat is given as its difference from the patient's typical (median)
    heartbeat. In cross-validation this generalized to new patients better
    than the raw shape, which varies a lot from person to person.
    """
    signal = bandpass(signal, SAMPLING_RATE)
    rr = rr_features(samples)

    kept = np.flatnonzero(
        usable & (samples >= BEFORE) & (samples + AFTER <= len(signal))
    )
    beats = signal[samples[kept][:, None] + np.arange(-BEFORE, AFTER)]

    # Drop flat segments (no signal)
    valid = beats.std(axis=1) > 1e-6
    beats, kept = beats[valid], kept[valid]

    # The typical beat is found without looking at the labels
    typical = np.median(beats, axis=0)
    difference = np.clip((beats - typical) / typical.std(), -10, 10)

    X = difference[:, None, ::DOWNSAMPLE].astype(np.float32)
    return X, rr[kept], kept


def make_inputs(signal, samples, symbols):
    """Return (beats, rr, labels, symbols) from a signal and its annotations."""
    is_beat = np.isin(symbols, list(BEAT_SYMBOLS))
    samples, symbols = samples[is_beat], symbols[is_beat]

    X, rr, kept = beat_inputs(signal, samples, np.isin(symbols, list(LABELS)))
    symbols = symbols[kept]
    y = np.array([LABELS[symbol] for symbol in symbols], dtype=np.int64)
    return X, rr, y, symbols


def read_record(record_id):
    """Return (signal, samples, symbols) for one MIT-BIH record."""
    path = str(DATA_DIR / record_id)
    record = wfdb.rdrecord(path)
    annotation = wfdb.rdann(path, "atr")

    if LEAD not in record.sig_name:
        raise ValueError(
            f"{LEAD} lead not found in record {record_id}: {record.sig_name}"
        )
    signal = record.p_signal[:, record.sig_name.index(LEAD)]
    return signal, annotation.sample, np.array(annotation.symbol)


def load_record(record_id):
    """Return (beats, rr, labels, symbols) for one MIT-BIH record."""
    return make_inputs(*read_record(record_id))


def load_svdb_record(record_id):
    """Return (beats, rr, labels, symbols) for one Supraventricular record."""
    path = str(SVDB_DIR / record_id)
    record = wfdb.rdrecord(path)
    annotation = wfdb.rdann(path, "atr")
    symbols = np.array(annotation.symbol)

    signal, samples = resample(
        record.p_signal[:, record.sig_name.index(SVDB_LEAD)],
        annotation.sample, record.fs,
    )
    # Unlike MIT-BIH, the markers are not placed on the R-peak
    samples = samples + peak_offset(signal, samples, symbols)
    return make_inputs(signal, samples, symbols)
