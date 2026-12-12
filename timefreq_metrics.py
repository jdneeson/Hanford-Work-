import json
import argparse 
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from gwpy.timeseries import TimeSeries
from tqdm import tqdm

from tools import iter_events, prepare_event
from xoptimalsnr import xoptimalsnr
from run_config import RunConfig 
from selection import EventSelection 

def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate time-frequency metrics for a run."
    )
    parser.add_argument(
        "--run",
        default="O4c_LHO",
        help="Run identifier, for example O4c_LHO",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        help="Selection manifest; omit to process all correlated events",
    )
    return parser.parse_args()


args = parse_args()
run = RunConfig.from_name(args.run)

DATA_PATH = run.data_path
NAMES_FILE = run.correlation_file

if args.selection is None:
    OUTPUT_DIR = run.output_dir
else:
    OUTPUT_DIR = (
        run.output_dir
        / "selections"
        / args.selection.stem
    )

OUTPUT_FILE = OUTPUT_DIR / "timefreq_metrics.h5"
PLOT_DIR = OUTPUT_DIR / "plots" / "timefreq_metrics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL_NAME = "calib_highpass"

metric_fields = [
    "snr",
    "h_rss",
    "h_peak",
    "fchar",
    "bandwidth",
    "tchar",
    "duration",
    "tchar_weighted",
    "duration_weighted",
]

with NAMES_FILE.open("r", encoding="utf-8") as file:
    correlations = json.load(file)

correlation_names = set(correlations["glitch_names"])
matches_by_event = {
    match["event_name"]: match
    for match in correlations.get("matches", [])
}

if args.selection is None:
    selected_names = correlation_names
else:
    selection = EventSelection.load(
        args.selection,
        expected_run=run.name,
    )
    selected_names = set(selection.event_names)

    missing_matches = selected_names - matches_by_event.keys()
    if missing_matches:
        raise ValueError(
            f"{len(missing_matches)} selected events have no correlation "
            "match/window; time-frequency metrics require those windows. "
            f"Examples: {sorted(missing_matches)[:5]}"
        )

    selected_names &= correlation_names

if not selected_names:
    raise ValueError(f"No correlated events selected for {run.name}")

results = []

for event in tqdm(
    iter_events(DATA_PATH, event_names=selected_names),
    total=len(selected_names),
    desc="Calculating metrics",
    unit="event",
):
    event_name = event["name"]

    if CHANNEL_NAME not in event["channels"]:
        print(f"Skipping {event_name}: channel {CHANNEL_NAME} is missing")
        continue

    match = matches_by_event.get(event_name)
    if match is None:
        print(f"Skipping {event_name}: no correlation match found")
        continue

    prepared_white = prepare_event(
        event,
        channel_name=CHANNEL_NAME,
        whiten=True,
    )
    prepared_raw = prepare_event(
        event,
        channel_name=CHANNEL_NAME,
        whiten=False,
    )

    white = np.asarray(prepared_white["strain"], dtype=np.float64)
    gps_white = np.asarray(prepared_white["gps"], dtype=np.float64)
    raw = np.asarray(prepared_raw["strain"], dtype=np.float64)
    gps_raw = np.asarray(prepared_raw["gps"], dtype=np.float64)

    dt = float(prepared_raw["dt"])
    fs = 1.0 / dt

    if not np.isfinite(fs) or fs <= 0:
        print(f"Skipping {event_name}: invalid sampling rate")
        continue

    if not np.all(np.isfinite(white)) or not np.all(np.isfinite(raw)):
        print(f"Skipping {event_name}: non-finite waveform values")
        continue

    matched_window = match["event_window"]
    start = int(matched_window["start"])
    end = int(matched_window["end"])

    if start < 0 or end > white.size or end <= start:
        print(f"Skipping {event_name}: invalid matched window ({start}, {end})")
        continue

    white_window = white[start:end]
    if white_window.size < 2:
        print(f"Skipping {event_name}: matched window is too small")
        continue

    # Map the whitened matched-window times onto the raw series. This avoids
    # assuming whitening preserved the exact array indices.
    raw_start = int(np.searchsorted(gps_raw, gps_white[start], side="left"))
    raw_end = int(
        np.searchsorted(gps_raw, gps_white[end - 1], side="right")
    )

    if raw_start < 0 or raw_end > raw.size or raw_end <= raw_start:
        print(f"Skipping {event_name}: matched window is outside raw data")
        continue

    raw_window = raw[raw_start:raw_end]
    raw_window_gps = gps_raw[raw_start:raw_end]

    same_grid = (
        raw_window.size == white_window.size
        and np.allclose(
            raw_window_gps,
            gps_white[start:end],
            rtol=0,
            atol=0.1 * dt,
        )
    )
    if not same_grid:
        print(f"Skipping {event_name}: raw and whitened window grids differ")
        continue

    if raw.size < int(4 * fs):
        print(f"Skipping {event_name}: too little data for a 4-second PSD")
        continue

    # Estimate the PSD from the full, unwhitened event waveform.
    raw_timeseries = TimeSeries(
        raw,
        t0=float(gps_raw[0]),
        sample_rate=fs,
    )
    psd = raw_timeseries.psd(
        fftlength=4,
        overlap=2,
        method="median",
        window="hann",
    )

    # Raw strain + its PSD: physical amplitudes and noise-weighted metrics.
    raw_metrics = xoptimalsnr(
        h=raw_window[:, np.newaxis],
        t0=0.0,
        fs=fs,
        S=psd.value,
        F0=psd.frequencies.value,
        dF=None,
        Fmin=25,
        Fmax=fs / 2,
    )

    # Whitened strain with flat/no PSD weighting: waveform-shape metrics.
    white_metrics = xoptimalsnr(
        h=white_window[:, np.newaxis],
        t0=0.0,
        fs=fs,
        S=None,
        F0=None,
        dF=None,
        Fmin=25,
        Fmax=fs / 2,
    )

    results.append({
        "event_name": event_name,
        "event_gps": float(event["event_gps"]),
        "snr": raw_metrics[0],
        "h_rss": raw_metrics[1],
        "h_peak": raw_metrics[2],
        "fchar": white_metrics[3],
        "bandwidth": white_metrics[4],
        "tchar": white_metrics[5],
        "duration": white_metrics[6],
        "tchar_weighted": raw_metrics[7],
        "duration_weighted": raw_metrics[8],
    })

if not results:
    raise RuntimeError(
        "No events produced metrics; output was not written. "
        "Check the shard directory, channel, correlation JSON, and matched windows."
    )

print(f"Calculated metrics for {len(results)} events")

# Save all event metrics in one combined file, outside the input shard directory.
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with h5py.File(OUTPUT_FILE, "w") as archive:
    group = archive.create_group("metrics/xoptimalsnr")
    group.attrs["snr_source"] = "unwhitened matched window; PSD from full event"
    group.attrs["h_peak_source"] = "unwhitened matched window"
    group.attrs["h_rss_source"] = "unwhitened matched window"
    group.attrs["shape_metrics_source"] = "whitened matched window; flat weighting"
    group.attrs["weighted_time_metrics_source"] = (
        "unwhitened matched window and PSD from full event"
    )

    group.create_dataset(
        "event_name",
        data=np.asarray(
            [result["event_name"] for result in results],
            dtype=h5py.string_dtype(encoding="utf-8"),
        ),
    )
    group.create_dataset(
        "event_gps",
        data=np.asarray([result["event_gps"] for result in results]),
    )

    for field in metric_fields:
        group.create_dataset(
            field,
            data=np.asarray([result[field] for result in results], dtype=np.float64),
        )

# Plot bulk distributions across the sample.
for field in metric_fields:
    values = np.asarray(
        [result[field] for result in results],
        dtype=np.float64,
    )
    values = values[np.isfinite(values)]

    if values.size == 0:
        print(f"Skipping {field}: no finite values")
        continue

    mean = np.mean(values)
    std = np.std(values)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        values,
        bins=100,
        color="steelblue",
        alpha=0.75,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axvline(
        mean,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"mean = {mean:.3g}",
    )
    ax.axvspan(
        mean - std,
        mean + std,
        color="black",
        alpha=0.10,
        label=f"±1 std = {std:.3g}",
    )

    ax.set_xlabel(field)
    ax.set_ylabel("Number of events")
    ax.set_title(
        f"{field} distribution\n"
        f"mean = {mean:.3g}, std = {std:.3g}, N = {values.size}"
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{field}.png", dpi=150)
    plt.close(fig)