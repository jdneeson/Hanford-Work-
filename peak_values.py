import argparse 
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tools import iter_events
from run_config import RunConfig 


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot peak amplitudes for correlated events."
    )
    parser.add_argument(
        "--run",
        default="O4b_LHO",
        help="Run identifier, for example O4c_LHO",
    )
    return parser.parse_args()


args = parse_args()
run = RunConfig.from_name(args.run)

DATA_PATH = run.data_path
RESULTS_FILE = run.correlation_file
OUTPUT_FILE = run.output_dir / "glitch_amplitudes.png"
CHANNEL_NAME = "calib"


with RESULTS_FILE.open(encoding="utf-8") as file:
    correlations = json.load(file)

selected_names = (
    set(correlations.get("glitch_names", []))
    | set(correlations.get("old_glitch_names", []))
)

peak_values = []

for event in iter_events(DATA_PATH, event_names=selected_names):
    channel = event["channels"].get(CHANNEL_NAME)
    if channel is None:
        print(f"Skipping {event['name']}: channel {CHANNEL_NAME} is missing")
        continue

    values = np.asarray(channel["values"], dtype=np.float64)
    finite_values = values[np.isfinite(values)]

    if finite_values.size == 0:
        print(f"Skipping {event['name']}: no finite samples")
        continue

    peak_values.append(np.max(np.abs(finite_values)))

peak_values = np.asarray(peak_values, dtype=np.float64)

if peak_values.size == 0:
    raise RuntimeError(
        f"No usable {CHANNEL_NAME!r} data found in shards under {DATA_PATH}"
    )

mean = np.mean(peak_values)
std = np.std(peak_values) 
print(mean, std)
print(np.min(peak_values))

fig, ax = plt.subplots(figsize=(8, 5))
bins = np.linspace(np.min(peak_values), 1e-16, 101)
ax.hist(peak_values, bins=bins)
ax.set_xlabel("Peak strain amplitude")
ax.set_ylabel("Number of glitches")
ax.set_title(f"Amplitude distribution (N = {peak_values.size})")
ax.grid(alpha=0.25)

fig.tight_layout()
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_FILE, dpi=150)
plt.close(fig)

print(f"Saved plot: {OUTPUT_FILE}")