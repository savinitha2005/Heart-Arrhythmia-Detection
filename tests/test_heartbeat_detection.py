import numpy as np
import pytest
from conftest import RATE, make_ecg

from config import BEAT_SYMBOLS, DATA_DIR
from ecg_data import read_record
from heartbeat_detection import (
    detect_heartbeats, likely_double_counting, match_beats,
)


def test_finds_every_beat_once(regular_ecg):
    signal, beats = regular_ecg
    detected = detect_heartbeats(signal)
    assert len(detected) == len(beats)
    assert np.abs(detected - beats).max() <= 2


@pytest.mark.parametrize("height", [0.6, 1.0])
def test_tall_t_waves_are_not_counted(height):
    times = 1 + 0.8 * np.arange(100)
    assert len(detect_heartbeats(make_ecg(times, 82, t_wave=height))) == 100


def test_finds_early_wide_beats():
    times = 1 + 0.8 * np.arange(100)
    wide = range(10, 100, 10)
    times[list(wide)] -= 0.25
    signal = make_ecg(times, 82, wide=wide)
    pairs = match_beats(np.round(times * RATE), detect_heartbeats(signal))
    assert len(pairs) == 100


def test_flat_signal_gives_no_crash():
    assert len(detect_heartbeats(np.zeros(RATE * 60))) == 0


def test_warning_only_when_beats_are_counted_twice(regular_ecg):
    signal, beats = regular_ecg
    assert not likely_double_counting(beats, signal)
    doubled = np.sort(np.concatenate([beats, beats + int(0.25 * RATE)]))
    assert likely_double_counting(doubled, signal)


def test_match_beats_pairs_the_closest():
    expert = np.array([1000, 2000, 3000])
    detected = np.array([960, 1005, 2010, 3100])
    assert match_beats(expert, detected).tolist() == [[0, 1], [1, 2]]


@pytest.mark.skipif(not (DATA_DIR / "100.dat").exists(),
                    reason="MIT-BIH is not downloaded")
def test_real_record():
    signal, samples, symbols = read_record("100")
    expert = samples[np.isin(symbols, list(BEAT_SYMBOLS))]
    detected = detect_heartbeats(signal)
    found = len(match_beats(expert, detected))
    assert found / len(expert) > 0.99
    assert found / len(detected) > 0.99
