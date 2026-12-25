import numpy as np
import pandas as pd
import pytest
import torch
from conftest import RATE, ROOT, make_ecg
from streamlit.testing.v1 import AppTest

from inference import load_models
from predict import (
    RecordingError, analyze, default_lead, prepare_signal, read_leads,
    reliability_warnings,
)


def test_csv_is_read(tmp_path, regular_ecg):
    signal, _ = regular_ecg
    path = tmp_path / "ecg.csv"
    pd.DataFrame({"V1": signal, "II": signal}).to_csv(path, index=False)
    leads, rate = read_leads(path, 360)
    assert rate == 360
    assert default_lead(leads) == "II"
    assert np.allclose(leads["II"], signal)


@pytest.mark.parametrize("content", ["", "a,b\nx,y\n"])
def test_unusable_csv_is_explained(tmp_path, content):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises(RecordingError):
        read_leads(path, 360)


def test_csv_needs_a_sampling_rate(tmp_path):
    with pytest.raises(RecordingError, match="sampling rate"):
        read_leads(tmp_path / "ecg.csv")


def test_gaps_are_bridged():
    signal = np.array([0.0, np.nan, 2.0] * 100)
    assert np.isfinite(prepare_signal(signal, 360)).all()
    with pytest.raises(RecordingError):
        prepare_signal(np.full(100, np.nan), 360)


def test_too_short_recording_is_refused():
    with pytest.raises(RecordingError, match="heartbeats"):
        analyze(np.zeros(100), [], torch.device("cpu"))


def test_wide_early_beats_are_flagged():
    times = 1 + 0.8 * np.arange(100)
    wide = np.arange(10, 100, 10)
    times[wide] -= 0.25
    device = torch.device("cpu")
    beats, probability = analyze(
        make_ecg(times, 82, wide=wide), load_models(device), device
    )
    is_wide = np.abs(beats[:, None] - times[wide] * RATE).min(axis=1) < 30
    assert probability[is_wide].min() > probability[~is_wide].max()


def test_warnings(regular_ecg):
    signal, beats = regular_ecg
    text = " ".join(reliability_warnings(beats, signal, "V5"))
    assert "short" in text and "MLII" in text and "twice" not in text


def test_app_starts():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "ECG heartbeat check"
