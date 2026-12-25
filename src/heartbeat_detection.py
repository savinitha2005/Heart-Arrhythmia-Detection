"""Find the heartbeats in a raw ECG, so that no expert markers are needed."""

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from config import SAMPLING_RATE
from ecg_data import bandpass

# Tuned on the MIT-BIH training and Supraventricular records only
QRS_BAND = [5, 20]              # Hz, where the QRS complex is strongest
ENERGY_WINDOW = 0.10            # seconds
REFRACTORY = 0.20               # seconds; two beats cannot be closer
THRESHOLD = 0.30                # share of the usual QRS energy nearby
SEARCHBACK_THRESHOLD = 0.22     # used only where a beat seems to be missing
SEARCHBACK_GAP = 1.6            # times the usual RR interval nearby
MIN_RR = 0.25                   # seconds; real beats are not closer than this
SHARP_BAND = [12, 35]           # Hz; T-waves have little energy here
SHARP_WINDOW = 0.055            # seconds on each side of the peak
T_WAVE_WINDOW = 0.36            # seconds after a beat where its T-wave can be
T_WAVE_SHARPNESS = 0.4          # a T-wave is less sharp than this share of the QRS
PEAK_WINDOW = 0.08              # seconds searched on each side for the R-peak

# Limits for likely_double_counting. On the development records they caught 6
# of 8 badly double-counted cases, with 1 false warning in 186 good ones
CLOSE_GAP = 0.45                # seconds
LONGER_NEXT_GAP = 1.15          # times the gap before
DULL_SHARPNESS = 0.8            # share of the sharper neighbour
MAX_CLOSE_DULL_SHARE = 0.06
MAX_CLOSE_SHARE = 0.20

LEVEL_BLOCK = 2.0               # seconds; must contain at least one beat
LEVEL_BLOCKS = 9                # blocks used for the local energy level
RR_BEATS = 9                    # intervals used for the local RR interval


def qrs_energy(signal):
    """Smoothed QRS strength at every sample."""
    band = butter(2, QRS_BAND, btype="bandpass", fs=SAMPLING_RATE, output="sos")
    power = sosfiltfilt(band, signal) ** 2
    window = int(ENERGY_WINDOW * SAMPLING_RATE)
    return np.sqrt(np.maximum(uniform_filter1d(power, window), 0))


def local_level(energy):
    """Usual QRS energy around every sample, robust to noise bursts."""
    block = int(LEVEL_BLOCK * SAMPLING_RATE)
    count = max(1, len(energy) // block)
    maxima = np.array([part.max() for part in np.array_split(energy, count)])
    level = median_filter(maxima, size=LEVEL_BLOCKS, mode="nearest")
    centers = (np.arange(count) + 0.5) * len(energy) / count
    return np.interp(np.arange(len(energy)), centers, level)


def add_missed_beats(beats, candidates, strength):
    """Look again, with a lower threshold, where the gap is unusually long."""
    if len(beats) < 3:
        return beats
    rr = np.diff(beats)
    usual_rr = median_filter(rr, size=RR_BEATS, mode="nearest")
    refractory = MIN_RR * SAMPLING_RATE

    added = []
    for i in np.flatnonzero(rr > SEARCHBACK_GAP * usual_rr):
        inside = (
            (candidates > beats[i] + refractory)
            & (candidates < beats[i + 1] - refractory)
            & (strength > SEARCHBACK_THRESHOLD)
        )
        if inside.any():
            added.append(candidates[inside][np.argmax(strength[inside])])
    return np.sort(np.concatenate([beats, np.array(added, dtype=beats.dtype)]))


def move_to_peaks(beats, signal):
    """Move each beat from the energy maximum to the R-peak."""
    half = int(PEAK_WINDOW * SAMPLING_RATE)
    windows = np.abs(signal)[beats[:, None] + np.arange(-half, half + 1)]
    return beats + windows.argmax(axis=1) - half


def sharpness(beats, signal):
    """Strength of the fast part of each detection, high for a QRS complex."""
    band = butter(2, SHARP_BAND, btype="bandpass", fs=SAMPLING_RATE, output="sos")
    fast = np.abs(sosfiltfilt(band, signal))
    half = int(SHARP_WINDOW * SAMPLING_RATE)
    positions = beats[:, None] + np.arange(-half, half + 1)
    return fast[np.clip(positions, 0, len(signal) - 1)].max(axis=1)


def remove_double_counts(beats, sharp):
    """Return the indices of real beats, without T-waves and other repeats."""
    kept = []
    for i in range(len(beats)):
        if kept:
            previous = kept[-1]
            gap = (beats[i] - beats[previous]) / SAMPLING_RATE
            if gap < MIN_RR:
                # Only one of the two can be a beat: the sharper one
                if sharp[i] > sharp[previous]:
                    kept[-1] = i
                continue
            if (gap < T_WAVE_WINDOW
                    and sharp[i] < T_WAVE_SHARPNESS * sharp[previous]):
                continue
        kept.append(i)
    return np.array(kept, dtype=np.int64)


def detect_heartbeats(signal):
    """Return the R-peak positions in a signal sampled at SAMPLING_RATE."""
    energy = qrs_energy(signal)
    candidates, _ = find_peaks(energy, distance=int(REFRACTORY * SAMPLING_RATE))
    half = int(PEAK_WINDOW * SAMPLING_RATE)
    candidates = candidates[
        (candidates >= half) & (candidates + half < len(signal))
    ]
    level = local_level(energy)[candidates]
    strength = energy[candidates] / np.maximum(level, 1e-9)

    peaks = move_to_peaks(candidates, bandpass(signal, SAMPLING_RATE))
    strong = strength > THRESHOLD
    beats = peaks[strong]
    beats = beats[remove_double_counts(beats, sharpness(beats, signal))]
    return np.unique(add_missed_beats(beats, peaks, strength))


def likely_double_counting(beats, signal):
    """True if many detections look like T-waves counted as heartbeats.

    A T-wave comes soon after a beat, is followed by a longer gap and is less
    sharp than its neighbours. Frequent early beats can look the same.
    """
    if len(beats) < 3:
        return False
    gaps = np.diff(beats) / SAMPLING_RATE
    before, after = gaps[:-1], gaps[1:]
    close = (before < CLOSE_GAP) & (after > LONGER_NEXT_GAP * before)

    sharp = sharpness(beats, signal)
    neighbour = np.maximum(np.maximum(sharp[:-2], sharp[2:]), 1e-9)
    dull = sharp[1:-1] / neighbour < DULL_SHARPNESS
    return bool(
        np.mean(close & dull) > MAX_CLOSE_DULL_SHARE
        or np.mean(close) > MAX_CLOSE_SHARE
    )


def match_beats(expert, detected, tolerance=0.15):
    """Pair expert and detected beats; return the index pairs."""
    limit = tolerance * SAMPLING_RATE
    pairs = []
    i = j = 0
    while i < len(expert) and j < len(detected):
        distance = abs(detected[j] - expert[i])
        if distance > limit:
            if detected[j] < expert[i]:
                j += 1
            else:
                i += 1
        # Skip to the next detection if it is a closer match
        elif (j + 1 < len(detected)
              and abs(detected[j + 1] - expert[i]) < distance):
            j += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)
