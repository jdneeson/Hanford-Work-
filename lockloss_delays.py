import json
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tools import iter_events
from run_config import RunConfig 
from selection import EventSelection 

def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate and plot delays from glitches to lockloss."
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
LOCKLOSS_FILE = run.lockloss_file
CORRELATION_FILE = run.correlation_file

if args.selection is None:
    OUTPUT_DIR = run.output_dir
else:
    OUTPUT_DIR = (
        run.output_dir
        / "selections"
        / args.selection.stem
        / "lockloss_delays"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ASSOCIATION_FILE = OUTPUT_DIR / "lockloss_associations.json"
PLOT_FILE = OUTPUT_DIR / "lockloss_delays.png"

LOCKLOSS_THRESHOLD_SECONDS = 2.0

with LOCKLOSS_FILE.open("r", encoding="utf-8") as file:
    lockloss_data = json.load(file)

lockloss_times = np.asarray(
    [event["gps"] for event in lockloss_data["events"]],
    dtype=np.float64,
)
lockloss_times = lockloss_times[np.isfinite(lockloss_times)]
lockloss_times.sort()

if lockloss_times.size == 0:
    raise ValueError(f"No valid lockloss GPS times found in {LOCKLOSS_FILE}")

with CORRELATION_FILE.open("r", encoding="utf-8") as file:
    correlations = json.load(file)

correlation_names = (
    set(correlations.get("glitch_names", []))
)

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

# Read shard events and retain only their names and GPS times.
glitches = [
    (event["name"], float(event["event_gps"]))
    for event in iter_events(DATA_PATH, event_names=selected_names)
]
if not glitches:
    raise ValueError(
        f"No selected events from {CORRELATION_FILE} were found "
        f"in the shards under {DATA_PATH}"
    )

glitch_times = np.asarray([gps for _, gps in glitches], dtype=np.float64)
next_indices = np.searchsorted(lockloss_times, glitch_times, side="right")

records = []
delays_for_plot = []

for (event_name, event_gps), next_index in zip(glitches, next_indices):
    if next_index < lockloss_times.size:
        next_lockloss_gps = float(lockloss_times[next_index])
        delay_seconds = next_lockloss_gps - event_gps
        associated = delay_seconds < LOCKLOSS_THRESHOLD_SECONDS
        delays_for_plot.append(delay_seconds)
    else:
        next_lockloss_gps = None
        delay_seconds = None
        associated = False

    records.append({
        "event_name": event_name,
        "event_gps": event_gps,
        "next_lockloss_gps": next_lockloss_gps,
        "delay_seconds": delay_seconds,
        "lockloss_associated": associated,
    })

records.sort(key=lambda record: (record["event_gps"], record["event_name"]))

associated_count = sum(
    record["lockloss_associated"] for record in records
)

output = {
    "data_path": str(DATA_PATH),
    "correlation_file": str(CORRELATION_FILE),
    "lockloss_file": str(LOCKLOSS_FILE),
    "association_rule": (
        f"delay_seconds < {LOCKLOSS_THRESHOLD_SECONDS} "
        "and lockloss occurs strictly after the glitch"
    ),
    "lockloss_threshold_seconds": LOCKLOSS_THRESHOLD_SECONDS,
    "event_count": len(records),
    "lockloss_associated_count": associated_count,
    "events": records,
}

ASSOCIATION_FILE.parent.mkdir(parents=True, exist_ok=True)
with ASSOCIATION_FILE.open("w", encoding="utf-8") as file:
    json.dump(output, file, indent=2)

print(
    f"Associated with lockloss: {associated_count}/{len(records)} events "
    f"(< {LOCKLOSS_THRESHOLD_SECONDS} s)"
)
print(f"Saved associations: {ASSOCIATION_FILE}")

# Plot delays for events that have a subsequent lockloss.
valid_delays = np.asarray(delays_for_plot, dtype=np.float64)
valid_delays = valid_delays[np.isfinite(valid_delays) & (valid_delays > 0)]

if valid_delays.size:
    if np.all(valid_delays == valid_delays[0]):
        bins = 10
    else:
        bins = np.logspace(
            np.log10(valid_delays.min()),
            np.log10(valid_delays.max()),
            100,
        )

    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(valid_delays, bins=bins)
    ax.axvline(
        LOCKLOSS_THRESHOLD_SECONDS,
        color="crimson",
        linestyle="--",
        label=f"{LOCKLOSS_THRESHOLD_SECONDS:g} s threshold",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Time from glitch to next lockloss [s]")
    ax.set_ylabel("Number of glitches")
    ax.set_title(f"Delay from glitch to next lockloss (N = {valid_delays.size})")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {PLOT_FILE}")
else:
    print("No positive delays to plot")