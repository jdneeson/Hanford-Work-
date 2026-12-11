import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tools import iter_events, prepare_event


DATA_PATH = Path("data/O4b_LHO")
RESULTS_FILE = Path("correlation_results_O4b_LHO.json")
OUTPUT_FILE = Path("glitch_amplitudes_O4b_hp.png")

SEARCH_CHANNEL = "calib_highpass"
PEAK_CHANNEL = "calib"  # Change to "calib_highpass" to compare


with RESULTS_FILE.open(encoding="utf-8") as file:
    correlations = json.load(file)

selected_names = (
    set(correlations.get("glitch_names", []))
    | set(correlations.get("old_glitch_names", []))
)
matches_by_event = {
    match["event_name"]: match
    for match in correlations.get("matches", [])
}

if not selected_names:
    raise ValueError(f"No event names found in {RESULTS_FILE}")

peak_values = []

for event in iter_events(DATA_PATH, event_names=selected_names):
    event_name = event["name"]

    match = matches_by_event.get(event_name)
    if match is None:
        print(f"Skipping {event_name}: no correlation match/window found")
        continue

    if SEARCH_CHANNEL not in event["channels"]:
        print(f"Skipping {event_name}: channel {SEARCH_CHANNEL} is missing")
        continue

    if PEAK_CHANNEL not in event["channels"]:
        print(f"Skipping {event_name}: channel {PEAK_CHANNEL} is missing")
        continue

    # The match's sample indices refer to the whitened search-channel series.
    search = prepare_event(
        event,
        channel_name=SEARCH_CHANNEL,
        whiten=True,
    )
    search_gps = np.asarray(search["gps"], dtype=np.float64)

    start = int(match["event_window"]["start"])
    end = int(match["event_window"]["end"])

    if start < 0 or end > search_gps.size or end <= start:
        print(f"Skipping {event_name}: invalid matched window ({start}, {end})")
        continue

    # Convert the matched window to a half-open GPS interval [start, end).
    window_start_gps = search_gps[start]
    window_end_gps = (
        search_gps[end]
        if end < search_gps.size
        else search_gps[-1] + float(search["dt"])
    )

    # Read the selected channel without whitening and find samples at those times.
    peak_data = prepare_event(
        event,
        channel_name=PEAK_CHANNEL,
        whiten=False,
    )
    values = np.asarray(peak_data["strain"], dtype=np.float64)
    gps = np.asarray(peak_data["gps"], dtype=np.float64)

    in_window = (gps >= window_start_gps) & (gps < window_end_gps)
    samples = values[in_window]
    samples = samples[np.isfinite(samples)]

    if samples.size == 0:
        print(
            f"Skipping {event_name}: no finite {PEAK_CHANNEL} samples "
            "in matched window"
        )
        continue

    peak_values.append(np.max(np.abs(samples)))

peak_values = np.asarray(peak_values, dtype=np.float64)

if peak_values.size == 0:
    raise RuntimeError(
        "No usable matched-window amplitudes were calculated. "
        "Check the shard directory, correlation matches, and channel names."
    )

mean = np.mean(peak_values)
std = np.std(peak_values)

print(f"Events measured: {peak_values.size}")
print(f"Mean peak amplitude: {mean}")
print(f"Standard deviation: {std}")
print(f"Minimum peak amplitude: {np.min(peak_values)}")
print(f"Maximum peak amplitude: {np.max(peak_values)}")

fig, ax = plt.subplots(figsize=(8, 5))
bins = np.linspace(np.min(peak_values), 5e-17, 101)
ax.hist(peak_values, bins=bins)
ax.set_xlabel(f"Matched-window peak amplitude ({PEAK_CHANNEL})")
ax.set_ylabel("Number of glitches")
ax.set_title(
    f"Matched-window amplitude distribution "
    f"(N = {peak_values.size})"
)
ax.grid(alpha=0.25)

fig.tight_layout()
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_FILE, dpi=150)
plt.close(fig)

print(f"Saved plot: {OUTPUT_FILE}")