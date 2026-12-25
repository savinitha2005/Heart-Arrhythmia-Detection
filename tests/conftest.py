import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "src")]

RATE = 360


def make_ecg(beat_times, seconds, t_wave=0.3, wide=()):
    """A simple artificial ECG: a sharp QRS and a slow T-wave per beat."""
    time = np.arange(int(seconds * RATE)) / RATE
    signal = np.random.default_rng(0).normal(0, 0.01, len(time))
    for i, beat in enumerate(beat_times):
        if i in wide:  # like a ventricular beat: wide and inverted
            signal -= 1.5 * np.exp(-((time - beat) / 0.035) ** 2 / 2)
        else:
            signal += np.exp(-((time - beat) / 0.010) ** 2 / 2)
        signal += t_wave * np.exp(-((time - beat - 0.25) / 0.040) ** 2 / 2)
    return signal


@pytest.fixture
def regular_ecg():
    """(signal, beat positions) for 100 beats at 75 per minute."""
    times = 1 + 0.8 * np.arange(100)
    return make_ecg(times, 82), np.round(times * RATE).astype(int)
