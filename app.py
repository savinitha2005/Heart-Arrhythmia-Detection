"""Web app: find abnormal heartbeats in an ECG recording.

    streamlit run app.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import wfdb

from config import DATA_DIR, SAMPLING_RATE, TEST_RECORDS, THRESHOLD_PATH
from inference import get_device, load_models
from predict import (
    RecordingError, analyze, default_lead, heart_rate, prepare_signal,
    read_leads, reliability_warnings, results_table,
)

NORMAL_COLOR = "#257de0"
ABNORMAL_COLOR = "#dc3c3d"
SIGNAL_COLOR = "#808080"
WINDOW_SECONDS = 10


@st.cache_resource
def get_models():
    device = get_device()
    return load_models(device), device


@st.cache_data(show_spinner="Finding and checking heartbeats...", max_entries=5)
def analyze_lead(samples, rate, lead):
    """Return (signal, beats, probabilities, warnings) for one lead."""
    signal = prepare_signal(samples, rate)
    beats, probability = analyze(signal, *get_models())
    return signal, beats, probability, reliability_warnings(beats, signal, lead)


def read_uploads(uploads, rate):
    """Return (recording name, leads, sampling rate) from uploaded files."""
    files = {Path(upload.name).name: upload.getvalue() for upload in uploads}
    tables = [name for name in files if name.lower().endswith(".csv")]
    headers = [name for name in files if name.lower().endswith(".hea")]
    if len(tables) + len(headers) != 1:
        raise RecordingError(
            "Upload one recording: either a CSV file, or a .hea file together "
            "with its .dat file."
        )

    with tempfile.TemporaryDirectory() as folder:
        for name, content in files.items():
            (Path(folder) / name).write_bytes(content)
        if tables:
            path = Path(folder) / tables[0]
        else:
            path = (Path(folder) / headers[0]).with_suffix("")
            # The header names its data files; they must be among the uploads
            try:
                needed = set(wfdb.rdheader(str(path)).file_name or [])
            except Exception as error:
                raise RecordingError(f"The .hea file cannot be read: {error}")
            missing = needed - set(files)
            if missing:
                raise RecordingError(
                    f"Also upload: {', '.join(sorted(missing))}"
                )
        leads, rate = read_leads(path, rate)
        return path.stem, leads, rate


def choose_recording():
    """Sidebar controls; return (name, leads, rate) or None."""
    examples = [r for r in TEST_RECORDS if (DATA_DIR / f"{r}.dat").exists()]
    options = ["Upload a file"] + (["Example recording"] if examples else [])
    if st.radio("Recording", options) == "Example recording":
        record_id = st.selectbox("MIT-BIH test record", examples)
        return record_id, *read_leads(DATA_DIR / record_id)

    uploads = st.file_uploader(
        "CSV file, or .hea and .dat files", type=["csv", "hea", "dat"],
        accept_multiple_files=True,
    )
    rate = None
    if any(upload.name.lower().endswith(".csv") for upload in uploads):
        rate = st.number_input(
            "Sampling rate (Hz)", min_value=50, max_value=10000, value=None,
            step=1, help="Samples per second. A wrong value gives wrong results.",
        )
        if rate is None:
            st.info("Enter the sampling rate to continue.")
            return None
    return read_uploads(uploads, rate) if uploads else None


def ecg_chart(signal, results, start):
    """The ECG from start (seconds), with every heartbeat marked."""
    first = int(start * SAMPLING_RATE)
    piece = signal[first:first + WINDOW_SECONDS * SAMPLING_RATE]
    line = pd.DataFrame({
        "Time": (first + np.arange(len(piece))) / SAMPLING_RATE, "ECG": piece,
    })
    shown = results[
        results["Time_Seconds"].between(line["Time"].min(), line["Time"].max())
    ]
    marks = pd.DataFrame({
        "Time": shown["Time_Seconds"],
        "ECG": signal[(shown["Time_Seconds"] * SAMPLING_RATE).round().astype(int)],
        "Heartbeat": np.where(shown["Abnormal"], "Flagged abnormal", "Normal"),
        "Probability": shown["Probability_Abnormal"],
    })

    x = alt.X("Time:Q", title="Time (seconds)",
              scale=alt.Scale(domain=[start, start + WINDOW_SECONDS], nice=False))
    y = alt.Y("ECG:Q", title="ECG signal", scale=alt.Scale(zero=False))
    kinds = ["Normal", "Flagged abnormal"]
    signal_line = alt.Chart(line).mark_line(
        color=SIGNAL_COLOR, strokeWidth=1.5
    ).encode(x=x, y=y)
    # Shape as well as color, so the difference does not rely on color alone
    beat_marks = alt.Chart(marks).mark_point(
        filled=True, size=110, opacity=1
    ).encode(
        x=x, y=y,
        color=alt.Color("Heartbeat:N", scale=alt.Scale(
            domain=kinds, range=[NORMAL_COLOR, ABNORMAL_COLOR])),
        shape=alt.Shape("Heartbeat:N", scale=alt.Scale(
            domain=kinds, range=["circle", "triangle-down"])),
        tooltip=[
            alt.Tooltip("Heartbeat:N"),
            alt.Tooltip("Probability:Q", title="Probability abnormal", format=".0%"),
            alt.Tooltip("Time:Q", title="Time (s)", format=".2f"),
        ],
    )
    return (signal_line + beat_marks).properties(height=320).configure_legend(
        orient="top", title=None
    )


def overview_chart(results, minutes):
    """Flagged heartbeats in each minute of the recording."""
    minute = (results["Time_Seconds"] // 60).astype(int)
    counts = results.groupby(minute)["Abnormal"].sum().reindex(
        range(int(np.ceil(minutes))), fill_value=0
    )
    table = pd.DataFrame({"Minute": counts.index + 1, "Flagged": counts.values})
    return alt.Chart(table).mark_bar(
        color=NORMAL_COLOR, cornerRadiusTopLeft=4, cornerRadiusTopRight=4
    ).encode(
        x=alt.X("Minute:O", title="Minute of the recording",
                axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        y=alt.Y("Flagged:Q", title="Flagged heartbeats",
                axis=alt.Axis(tickMinStep=1)),
        tooltip=["Minute:O", "Flagged:Q"],
    ).properties(height=200)


def move_to_flagged(times, direction, last_start):
    """Show the next or previous flagged heartbeat outside the window."""
    start = st.session_state["start"]
    if direction > 0:
        found = times[times > start + WINDOW_SECONDS]
        target = found[0] if len(found) else None
    else:
        found = times[times < start]
        target = found[-1] if len(found) else None
    if target is not None:
        st.session_state["start"] = int(
            np.clip(target - WINDOW_SECONDS / 2, 0, last_start)
        )


def show_ecg(signal, results, recording_key):
    last_start = max(0, int(len(signal) / SAMPLING_RATE) - WINDOW_SECONDS)
    # Go back to the beginning when another recording is opened
    if st.session_state.get("shown") != recording_key:
        st.session_state["shown"] = recording_key
        st.session_state["start"] = 0

    times = results.loc[results["Abnormal"], "Time_Seconds"].to_numpy()
    start = st.session_state["start"]
    previous, following, _ = st.columns([1, 1, 2])
    previous.button(
        "Previous flagged", on_click=move_to_flagged, width="stretch",
        args=(times, -1, last_start), disabled=not np.any(times < start),
    )
    following.button(
        "Next flagged", on_click=move_to_flagged, width="stretch",
        args=(times, 1, last_start),
        disabled=(start >= last_start
                  or not np.any(times > start + WINDOW_SECONDS)),
    )
    if last_start > 0:
        st.slider("Start time (seconds)", 0, last_start, key="start")
    st.altair_chart(
        ecg_chart(signal, results, st.session_state["start"]), width="stretch"
    )


def main():
    st.set_page_config(page_title="ECG heartbeat check", layout="wide")
    st.title("ECG heartbeat check")
    st.caption("Research tool. Not for diagnosis or medical decisions.")

    try:
        with st.sidebar:
            recording = choose_recording()
            if recording:
                name, leads, rate = recording
                names = list(leads)
                lead = st.selectbox(
                    "Lead", names, index=names.index(default_lead(names)),
                    help="The model was trained on lead MLII.",
                )
        if not recording:
            st.write("Choose a recording in the sidebar to begin.")
            return
        signal, beats, probability, warnings = analyze_lead(
            leads[lead], rate, lead
        )
    except RecordingError as error:
        st.error(str(error))
        return

    results = results_table(beats, probability, float(np.load(THRESHOLD_PATH)))
    minutes = len(signal) / SAMPLING_RATE / 60
    flagged = int(results["Abnormal"].sum())

    for warning in warnings:
        st.warning(f"**Check these results.** {warning}", icon="⚠️")

    columns = st.columns(4)
    columns[0].metric("Heartbeats", f"{len(results):,}")
    columns[1].metric("Flagged abnormal", f"{flagged:,}")
    columns[2].metric("Share flagged", f"{flagged / len(results):.1%}")
    columns[3].metric("Typical heart rate", f"{heart_rate(beats):.0f}/min")

    st.subheader("ECG")
    show_ecg(signal, results, (name, lead, rate, len(signal)))

    st.subheader("Flagged heartbeats over time")
    st.altair_chart(overview_chart(results, minutes), width="stretch")

    st.subheader("All heartbeats")
    only_flagged = st.checkbox("Show only flagged heartbeats", value=True)
    st.dataframe(
        results[results["Abnormal"]] if only_flagged else results,
        hide_index=True, width="stretch", height=300,
        column_config={
            "Time_Seconds": st.column_config.NumberColumn(
                "Time (seconds)", format="%.2f"),
            "Probability_Abnormal": st.column_config.NumberColumn(
                "Probability abnormal", format="percent"),
            "Abnormal": "Flagged abnormal",
        },
    )
    st.download_button(
        "Download all heartbeats (CSV)", results.to_csv(index=False),
        file_name=f"{name}_heartbeats.csv", mime="text/csv",
    )


main()
