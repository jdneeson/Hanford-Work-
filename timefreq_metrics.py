from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from gwpy.timeseries import TimeSeries
from tqdm import tqdm

from tools import iter_events, prepare_event
from xoptimalsnr import xoptimalsnr


INPUT_PATH = "data/O4c_LHO"
NAMES_FILE = "correlation_results_O4c_LHO.json"
CHANNEL_NAME = "calib_highpass"
PLOT_DIR = Path("plots/timefreq_metrics")
METRICS_FILE = Path("data/timefreq_metrics_O4c_LHO.h5")

PLOT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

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

results = []

with open(NAMES_FILE, "r", encoding="utf-8") as file:
    correlated_glitches = __import__("json").load(file)

selected_names = set(correlated_glitches["glitch_names"])
matches_by_event = {
    match["event_name"]: match
    for match in correlated_glitches.get("matches", [])
}

events = iter_events(INPUT_PATH, event_names=selected_names)

for event in tqdm(
    events,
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

    prepared = prepare_event(
        event,
        channel_name=CHANNEL_NAME,
        whiten=True,
    )
    waveform = np.asarray(prepared["strain"], dtype=np.float64)
    gps = np.asarray(prepared["gps"], dtype=np.float64)
    event_gps = float(prepared["event_gps"])
    fs = 1.0 / float(prepared["dt"])

    if not np.isfinite(fs) or fs <= 0:
        print(f"Skipping {event_name}: invalid sampling rate")
        continue

    # Use the window found by the correlation search, not a window around
    # the waveform's largest-amplitude sample.
    matched_window = match["event_window"]
    start = int(matched_window["start"])
    end = int(matched_window["end"])

    if start < 0 or end > waveform.size or end <= start:
        print(f"Skipping {event_name}: invalid matched window ({start}, {end})")
        continue

    waveform_window = waveform[start:end]
    if waveform_window.size < 2:
        print(f"Skipping {event_name}: matched window is too small")
        continue

    # Match timefreq_testing.py: estimate the PSD from the full prepared event.
    timeseries = TimeSeries(
        waveform,
        t0=float(gps[0]),
        sample_rate=fs,
    )
    psd = timeseries.psd(
        fftlength=4,
        overlap=2,
        method="median",
        window="hann",
    )

    metrics = xoptimalsnr(
        h=waveform_window[:, np.newaxis],
        t0=0.0,
        fs=fs,
        S=psd.value,
        F0=psd.frequencies.value,
        dF=None,
        Fmin=25,
        Fmax=fs / 2,
    )

    if len(metrics) == 7:
        (
            snr,
            h_rss,
            h_peak,
            fchar,
            bandwidth,
            tchar,
            duration,
        ) = metrics
        tchar_weighted = np.nan
        duration_weighted = np.nan
    elif len(metrics) == 11:
        (
            snr,
            h_rss,
            h_peak,
            fchar,
            bandwidth,
            tchar,
            duration,
            tchar_weighted,
            duration_weighted,
            _tfbox,
            _h_weighted,
        ) = metrics
    else:
        raise ValueError(f"Unexpected xoptimalsnr result length: {len(metrics)}")

    results.append({
        "event_name": event_name,
        "event_gps": event_gps,
        "snr": float(snr),
        "h_rss": float(h_rss),
        "h_peak": float(h_peak),
        "fchar": float(fchar),
        "bandwidth": float(bandwidth),
        "tchar": float(tchar),
        "duration": float(duration),
        "tchar_weighted": float(tchar_weighted),
        "duration_weighted": float(duration_weighted),
    })

print(f"Calculated metrics for {len(results)} events")

# Save all per-event scalar metrics together in the input HDF5 file.
event_names = np.asarray(
    [result["event_name"] for result in results],
    dtype=h5py.string_dtype(encoding="utf-8"),
)

with h5py.File(METRICS_FILE, "w") as archive:
    group = archive.create_group("metrics/xoptimalsnr")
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
            data=np.asarray([result[field] for result in results]),
        )

# Plot bulk distributions across the sample, rather than one plot per event.
for field in metric_fields:
    values = np.asarray([result[field] for result in results], dtype=np.float64)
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