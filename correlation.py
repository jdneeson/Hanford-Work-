import argparse
import json
from pathlib import Path

import numpy as np

from tools import iter_events, iter_prepared_events, prepare_event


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
        description="Search an HDF5 shard using sliding-window correlation."
    )
    parser.add_argument(
        "--template-data",
        type=Path,
        required=True,
        help="HDF5 file or shard directory containing full template events",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="HDF5 file or shard to search",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.8)
    return parser.parse_args()


def prepare_for_search(event):
    """Select and whiten the high-pass channel using tools.py."""
    return prepare_event(
        event,
        channel_name="calib_highpass",
        whiten=True,
    )


def sliding_window(data, segment_length, overlap_length, sample_rate):
    """Split data into fixed-size windows with the requested overlap."""
    data = np.asarray(data, dtype=np.float64)

    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive and finite")
    if segment_length <= 0:
        raise ValueError("segment_length must be positive")
    if overlap_length < 0 or overlap_length >= segment_length:
        raise ValueError("overlap must be >= 0 and less than segment_length")

    #could potentially add Hann windowing or similar here, not sure if necessary because I'm not doing frequency domain? 

    segment_size = int(round(segment_length * sample_rate))
    overlap_size = int(round(overlap_length * sample_rate))
    step = segment_size - overlap_size

    if segment_size <= 0 or step <= 0:
        raise ValueError("Window settings produce an invalid sample size")
    if data.size < segment_size:
        raise ValueError(
            f"Need at least {segment_size} samples for a window; "
            f"got {data.size}"
        )

    starts = range(0, data.size - segment_size + 1, step)
    windows = np.asarray(
        [data[start:start + segment_size] for start in starts],
        dtype=np.float64,
    )
    return windows, segment_size, step


def corr(
    data1,
    data2,
    dt,
    restrict_to_trigger=True,
    segment_length=0.2,
    overlap_length=0.18,
):
    """Find the strongest correlation between sliding windows of two events."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")

    data1 = np.asarray(data1, dtype=np.float64)
    data2 = np.asarray(data2, dtype=np.float64)

    restriction_start = 0
    if restrict_to_trigger:
        restriction_start = int(round(8.0 / dt))
        restriction_end = int(round(10.0 / dt))
        data1 = data1[restriction_start:restriction_end]
        data2 = data2[restriction_start:restriction_end]

    sample_rate = 1.0 / dt
    data1_windows, segment_size, step = sliding_window(
        data1, segment_length, overlap_length, sample_rate
    )
    data2_windows, template_segment_size, template_step = sliding_window(
        data2, segment_length, overlap_length, sample_rate
    )

    if segment_size != template_segment_size or step != template_step:
        raise ValueError("Event and template window settings do not match")

    norms1 = np.linalg.norm(data1_windows, axis=1, keepdims=True)
    norms2 = np.linalg.norm(data2_windows, axis=1, keepdims=True)

    data1_windows = np.divide(
        data1_windows,
        norms1,
        out=np.zeros_like(data1_windows),
        where=norms1 > 0,
    )
    data2_windows = np.divide(
        data2_windows,
        norms2,
        out=np.zeros_like(data2_windows),
        where=norms2 > 0,
    )

    fft1 = np.fft.rfft(data1_windows, axis=1, n=segment_size)
    fft2 = np.fft.rfft(data2_windows, axis=1, n=segment_size)

    products = fft1[:, np.newaxis, :] * np.conjugate(fft2[np.newaxis, :, :])
    correlations = np.fft.irfft(products, axis=2, n=segment_size)

    flat_index = int(np.argmax(np.abs(correlations)))
    event_window_index, template_window_index, lag_index = np.unravel_index(
        flat_index,
        correlations.shape,
    )

    event_window_start = restriction_start + int(event_window_index) * step
    template_window_start = (
        restriction_start + int(template_window_index) * step
    )

    window_indices = {
        "event_window": {
            "start": event_window_start,
            "end": event_window_start + segment_size,
        },
        "template_window": {
            "start": template_window_start,
            "end": template_window_start + segment_size,
        },
        "lag": int(lag_index),
    }

    return float(np.max(np.abs(correlations))), window_indices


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

    matches = {}

    for raw_event in iter_events(args.data):
        event_name = raw_event["name"]

        # Reuse prepared templates and avoid whitening them twice.
        event_data = selected_events.get(event_name)
        if event_data is None:
            event_data = prepare_for_search(raw_event)

        best_match = None
        best_correlation = -np.inf

        for selected_name, selected_event in selected_events.items():
            if event_name == selected_name:
                continue

            if not np.isclose(event_data["dt"], selected_event["dt"]):
                raise ValueError(
                    f"Sample-rate mismatch for {event_name} and "
                    f"{selected_name}"
                )

            correlation, window_indices = corr(
                event_data["strain"],
                selected_event["strain"],
                event_data["dt"],
            )

            if correlation > best_correlation:
                best_correlation = correlation
                best_match = {
                    "event_name": event_name,
                    "template_name": selected_name,
                    "correlation": correlation,
                    "event_window": window_indices["event_window"],
                    "template_window": window_indices["template_window"],
                    "lag": window_indices["lag"],
                }

        if best_match is not None and best_correlation >= args.threshold:
            matches[event_name] = best_match

    results = {
        "templates": sorted(selected_names),
        "glitch_names": sorted(matches),
        "matches": [matches[name] for name in sorted(matches)],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
