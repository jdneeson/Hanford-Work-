import argparse 
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tools import iter_events, prepare_event
from run_config import RunConfig 
from selection import EventSelection


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot matched-window peak amplitudes for a run."
    )
    parser.add_argument("--run", default="O4b_LHO")
    parser.add_argument(
        "--selection",
        type=Path,
        help="Selection manifest; omit to use all correlated events",
    )
    return parser.parse_args()


args = parse_args()
run = RunConfig.from_name(args.run)

DATA_PATH = run.data_path
RESULTS_FILE = run.correlation_file

if args.selection is None:
    OUTPUT_DIR = run.output_dir / "hpeak"
else:
    OUTPUT_DIR = (
        run.output_dir
        / "selections"
        / args.selection.stem
        / "hpeak"
    )

OUTPUT_FILE = OUTPUT_DIR / "glitch_amplitudes.png"

SEARCH_CHANNEL = "calib_highpass"
PEAK_CHANNEL = "calib"  # Change to "calib_highpass" to compare


with RESULTS_FILE.open(encoding="utf-8") as file:
    correlations = json.load(file)

correlation_names = (
    set(correlations.get("glitch_names", []))
    | set(correlations.get("old_glitch_names", []))
)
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
    selected_names = set(selection.event_names) & correlation_names

if not selected_names:
    raise ValueError(f"No correlated event names selected for {run.name}")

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