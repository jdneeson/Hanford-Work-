import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tools import iter_events, iter_prepared_events, load_event, prepare_event


# Preserve the selected event names from the existing old_correlation.py.
selected_names = {
    "event_1396832853.000000",
    "event_1396943944.000000",
    "event_1396960782.000000",
    "event_1397089211.000000",
    "event_1397123118.000000",
    "event_1397419479.000000",
    "event_1397556350.000000",
    "event_1397779267.000000",
    "event_1397903973.000000",
    "event_1398310825.000000",
    "event_1398450883.000000",
    "event_1398984684.000000",
    "event_1399005063.000000",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Search an HDF5 data shard against full event templates."
    )
    parser.add_argument(
        "--template-data",
        type=Path,
        required=True,
        help="HDF5 file or shard directory containing the full template events",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="HDF5 file or shard to search",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.8)
    return parser.parse_args()


def corr(data1, data2, dt, restrict_to_trigger=True):
    """Return circular cross-correlation values for two event waveforms."""
    data1 = np.asarray(data1, dtype=np.float64)
    data2 = np.asarray(data2, dtype=np.float64)

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")

    if restrict_to_trigger:
        # Use the existing 8–10 second section of each full event.
        start_idx = int(round(8.0 / dt))
        end_idx = int(round(10.0 / dt))
        data1 = data1[start_idx:end_idx]
        data2 = data2[start_idx:end_idx]

    if data1.shape != data2.shape:
        raise ValueError(
            "Correlation inputs must have matching shapes; "
            f"got {data1.shape} and {data2.shape}"
        )
    if data1.size == 0:
        raise ValueError("Correlation window contains no samples")

    norm1 = np.linalg.norm(data1)
    norm2 = np.linalg.norm(data2)
    if norm1 == 0 or norm2 == 0:
        return np.zeros(data1.size)

    data1 = data1 / norm1
    data2 = data2 / norm2

    fft1 = np.fft.rfft(data1)
    fft2 = np.fft.rfft(data2)
    return np.fft.irfft(fft1 * np.conjugate(fft2), n=data1.size)


def prepare_for_search(event):
    """Select and whiten the high-pass channel using tools.py."""
    return prepare_event(
        event,
        channel_name="calib_highpass",
        whiten=True,
    )


def save_confusion_plot(plot_path, confusion, threshold):
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(confusion, cmap="Blues")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Ignored", "Found"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Noise", "Glitch"])
    ax.set_xlabel("Classifier result")
    ax.set_ylabel("Manual classification")
    ax.set_title(f"Correlation threshold = {threshold}")

    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                confusion[row, column],
                ha="center",
                va="center",
                color=(
                    "white"
                    if confusion[row, column] > confusion.max() / 2
                    else "black"
                ),
            )

    fig.colorbar(image, ax=ax, label="Number of events")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def main(args=None):
    if args is None:
        args = parse_args()

    if not np.isfinite(args.threshold):
        raise ValueError("threshold must be finite")

    selected_events = {
        event["name"]: event
        for event in iter_prepared_events(
            args.template_data,
            channel_name="calib_highpass",
            whiten=True,
            event_names=selected_names,
        )
    }

    missing_names = selected_names - selected_events.keys()
    if missing_names:
        raise ValueError(
            f"Selected templates not found: {sorted(missing_names)}"
        )

    events_that_pass = set()
    all_names = set()

    for raw_event in iter_events(args.data):
        event_name = raw_event["name"]
        all_names.add(event_name)

        # Reuse prepared templates if they also occur in the search shard.
        # Otherwise prepare the search event through the same shared helper.
        event_data = selected_events.get(event_name)
        if event_data is None:
            event_data = prepare_for_search(raw_event)

        for selected_name, selected_event in selected_events.items():
            if event_name == selected_name:
                continue

            if not np.isclose(event_data["dt"], selected_event["dt"]):
                raise ValueError(
                    f"Sample-rate mismatch for {event_name} and "
                    f"{selected_name}"
                )

            correlations = corr(
                event_data["strain"],
                selected_event["strain"],
                event_data["dt"],
            )

            if np.max(np.abs(correlations)) >= args.threshold:
                events_that_pass.add(event_name)
                break

    results = {
        "template_data_file": str(args.template_data),
        "data_file": str(args.data),
        "threshold": args.threshold,
        "templates": sorted(selected_names),
        "all_event_names": sorted(all_names),
        "glitch_names": sorted(events_that_pass),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # This is meaningful as a per-shard confusion matrix only when the shard
    # contains the events whose names indicate the positive class.
    selected_in_shard = selected_names & all_names
    true_positives = selected_in_shard & events_that_pass
    false_negatives = selected_in_shard - events_that_pass
    false_positives = events_that_pass - selected_in_shard
    true_negatives = all_names - selected_in_shard - events_that_pass

    confusion = np.array([
        [len(true_negatives), len(false_positives)],
        [len(false_negatives), len(true_positives)],
    ])

    save_confusion_plot(args.plot, confusion, args.threshold)


def test(template_data_file, event_name1, event_name2):
    """Compare two events from the full template-data archive."""
    event1 = prepare_for_search(
        load_event(event_name1, filename=template_data_file)
    )
    event2 = prepare_for_search(
        load_event(event_name2, filename=template_data_file)
    )

    correlations = corr(
        event1["strain"],
        event2["strain"],
        event1["dt"],
    )
    print(np.max(np.abs(correlations)))


if __name__ == "__main__":
    main()
