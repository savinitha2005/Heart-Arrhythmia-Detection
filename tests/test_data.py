import numpy as np
import pytest

from config import (
    ABNORMAL_CLASSES, BEAT_LENGTH, DATA_DIR, NORMAL_CLASSES, SAMPLING_RATE,
    TEST_RECORDS, TRAIN_RECORDS,
)
from ecg_data import (
    beat_inputs, load_record, make_inputs, peak_offset, resample, rr_features,
)


def test_no_patient_is_in_both_splits():
    assert not set(TRAIN_RECORDS) & set(TEST_RECORDS)
    # Record 202 is the same person as 201, which is a training record
    assert "202" not in TEST_RECORDS


def test_labels_do_not_overlap():
    assert not NORMAL_CLASSES & ABNORMAL_CLASSES


def test_regular_rhythm_has_neutral_timing():
    assert np.allclose(rr_features(np.arange(50) * 300), 0)


def test_early_beat_changes_timing():
    samples = np.arange(50) * 300
    samples[25] -= 100
    features = rr_features(samples)
    assert features[25, 0] == pytest.approx(np.log(200 / 300))
    assert features[25, 1] == pytest.approx(np.log(400 / 300))


def test_resample_keeps_duration_and_positions():
    signal, samples = resample(np.zeros(128 * 10), np.array([128, 640]), 128)
    assert len(signal) == SAMPLING_RATE * 10
    assert samples.tolist() == [SAMPLING_RATE, 5 * SAMPLING_RATE]


def test_peak_offset_finds_shifted_markers(regular_ecg):
    signal, beats = regular_ecg
    symbols = np.array(["N"] * len(beats))
    assert abs(peak_offset(signal, beats - 10, symbols) - 10) <= 1


def test_inputs_have_the_shape_the_model_expects(regular_ecg):
    signal, beats = regular_ecg
    X, rr, kept = beat_inputs(signal, beats, np.ones(len(beats), bool))
    assert X.shape == (len(kept), 1, BEAT_LENGTH)
    assert rr.shape == (len(kept), 5)
    assert X.dtype == rr.dtype == np.float32
    assert np.isfinite(X).all()


def test_beats_without_a_full_window_are_dropped(regular_ecg):
    signal, beats = regular_ecg
    beats = np.concatenate([[10], beats, [len(signal) - 10]])
    _, _, kept = beat_inputs(signal, beats, np.ones(len(beats), bool))
    assert 0 not in kept and len(beats) - 1 not in kept


def test_unlabelled_beats_are_not_samples(regular_ecg):
    signal, beats = regular_ecg
    symbols = np.array(["N"] * len(beats))
    symbols[10], symbols[20] = "V", "Q"
    _, _, y, kept_symbols = make_inputs(signal, beats, symbols)
    assert "Q" not in kept_symbols
    assert y.sum() == 1


@pytest.mark.skipif(not (DATA_DIR / "100.dat").exists(),
                    reason="MIT-BIH is not downloaded")
def test_real_record_counts():
    _, _, y, _ = load_record("100")
    assert (len(y), y.sum()) == (2271, 34)
