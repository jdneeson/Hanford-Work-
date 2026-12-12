import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.time import Time

from tools import iter_events
from run_config import RunConfig 
from selection import EventSelection 
from duty_cycle import get_duty_cycle 


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the rate of selected events over an observing period."
    )
    parser.add_argument("--run", default="O4c_LHO")
    parser.add_argument(
        "--selection",
        type=Path,
        help="Selection manifest; omit to use all correlated events",
    )
    parser.add_argument("--start-gps", type=float)
    parser.add_argument("--end-gps", type=float)
    parser.add_argument(
        "--bin-days",
        type=float,
        default=7.0,
        help="Bin width in days (default: 7)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Override the default run-specific plot path",
    )
    parser.add_argument(
        "--host",
        default="nds-1.dcs.ligo-wa.caltech.edu",
        help="NDS host used to fetch observing-state data",
    )
    parser.add_argument("--port", type=int, default=31200)
    return parser.parse_args()


def main():
    args = parse_args()

    run = RunConfig.from_name(args.run)
    run_start, run_end = run.gps_interval()

    start_gps = run_start if args.start_gps is None else args.start_gps
    end_gps = run_end if args.end_gps is None else args.end_gps

    if not np.isfinite(start_gps) or not np.isfinite(end_gps):
        raise ValueError("GPS bounds must be finite")
    if start_gps >= end_gps:
        raise ValueError("--start-gps must be earlier than --end-gps")

    if args.selection is None:
        output_dir = run.output_dir
    else:
        output_dir = run.output_dir / "selections" / args.selection.stem

    output_file = args.output or output_dir / "glitch_rate.png"

    if not np.isfinite(args.start_gps) or not np.isfinite(args.end_gps):
        raise ValueError("GPS bounds must be finite")
    if args.start_gps >= args.end_gps:
        raise ValueError("--start-gps must be earlier than --end-gps")
    if not np.isfinite(args.bin_days) or args.bin_days <= 0:
        raise ValueError("--bin-days must be positive and finite")

    with run.correlation_file.open(encoding="utf-8") as file:
        correlations = json.load(file)

    correlation_names = set(correlations["glitch_names"])

    if args.selection is None:
        selected_names = correlation_names
    else:
        selection = EventSelection.load(
            args.selection,
            expected_run=run.name,
        )
        selected_names = set(selection.event_names) & correlation_names

    if not selected_names:
        raise ValueError(f"No correlated events selected for {run.name}")

    # iter_events supports a shard directory and filters by names and GPS range.
    events = iter_events(
        run.data_path,
        event_names=selected_names,
        start_gps=start_gps,
        end_gps=end_gps,
    )
    event_times = np.asarray(
        [float(event["event_gps"]) for event in events],
        dtype=np.float64,
    )

    # iter_events includes the end bound; use a half-open plotting period [start, end).
    event_times = event_times[
        (event_times >= start_gps) & (event_times < end_gps)
    ]

    bin_seconds = args.bin_days * 24 * 60 * 60
    week_seconds = 7 * 24 * 60 * 60

    edges = np.arange(start_gps, end_gps, bin_seconds)
    if edges.size == 0 or edges[0] != start_gps:
        edges = np.insert(edges, 0, start_gps)
    if edges[-1] < end_gps:
        edges = np.append(edges, end_gps)

    counts, _ = np.histogram(event_times, bins=edges)
    widths_seconds = np.diff(edges)
    rate_per_week = counts / widths_seconds * week_seconds
    centers = edges[:-1] + widths_seconds / 2

    # Get duty cycle for this period 
    duty_percent = []

    for start, end in zip(edges[:-1], edges[1:]):
        duty_percent.append(
            get_duty_cycle(start, end, host=args.host, port=args.port)
        )

    # Convert GPS bin positions to UTC for a readable calendar time axis.
    dates = Time(centers, format="gps").datetime
    widths_days = widths_seconds / (24 * 60 * 60)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(dates, rate_per_week, width=widths_days, align="center")

    #ax.axvline(Time(1437764808, format="gps").datetime, color="red", linestyle="--", label='ESD Bias Change')
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Selected events per week")
    ax.set_title(
        f"Selected event rate "
        f"({len(event_times)} events, {args.bin_days:g}-day bins)"
    )
    ax.grid(axis="y", alpha=0.25)

    # Plot duty cycle on top 
    ax_duty = ax.twinx()
    ax_duty.plot(
        dates,
        duty_percent,
        color="crimson",
        marker="o",
        label="Observing duty cycle",
    )
    ax_duty.set_ylabel("Observing duty cycle [%]")
    ax_duty.set_ylim(0, 100)

    rate_handles, rate_labels = ax.get_legend_handles_labels()
    duty_handles, duty_labels = ax_duty.get_legend_handles_labels()
    ax.legend(
        rate_handles + duty_handles,
        rate_labels + duty_labels,
        loc="upper left",
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_file, dpi=150)
    plt.close(fig)

    print(
        f"Found {len(event_times)} selected events in "
        f"[{start_gps}, {end_gps}) GPS."
    )
    print(f"Saved plot: {output_file}")


if __name__ == "__main__":
    main()