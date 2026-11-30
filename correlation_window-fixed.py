import json

import matplotlib.pyplot as plt
import numpy as np
from gwpy.timeseries import TimeSeries
from scipy.signal import correlate 

from tools import iter_prepared_events
from tqdm import tqdm 
from pathlib import Path 
import argparse 

#########################################

'''
- Split each event into sliding windows 
- For each A, calculate max correlation with all Bs; can be vectorised with matrices 
- Take max of those and store it. Loop over this process to do it for all As. 
- Compare the overall maximum to the threshold 
'''


DATA_FILE = 'data/correlation_shards/'   #'data/O4b_glitches_test.h5'
threshold = 0.30   # ~0.5 for 0 false negatives, ~0.8 for no false positives

# Old template bank when using strain channel 
selected_names = {
    'event_1396832853.000000',
    #'event_1396841611.000000',  
    #'event_1396905742.000000',
    'event_1396943944.000000',   # Necessary for threshold of 0.5
    'event_1396960782.000000',
    #'event_1396963806.000000',
    #'event_1397033913.000000',
    #'event_1397052394.000000',
    #'event_1397067248.000000',
    'event_1397089211.000000',   # Necessary for threshold of 0.5
    'event_1397123118.000000',
    #'event_1397138111.000000',
    #'event_1397152128.000000',
    #'event_1397216198.000000',
    'event_1397419479.000000',
    'event_1397556350.000000',   # Necessary for threshold of 0.5 # add back in 
    #'event_1397669097.000000',
    #'event_1397706176.000000',
    'event_1397779267.000000',
    #'event_1397896895.000000',
    'event_1397903973.000000',
    #'event_1398118929.000000',
    'event_1398310825.000000',   # Necessary for threshold of 0.5
    #'event_1398356224.000000',
    #'event_1398458160.000000',
    'event_1398450883.000000',   # Necessary for threshold of 0.5
    #'event_1398581067.000000',
    #'event_1398587917.000000',
    #'event_1398745963.000000',
    #'event_1398561301.000000',                   
    #'event_1398581067.000000',
    #'event_1398587917.000000',
    #'event_1398748571.000000',
    'event_1398984684.000000',   # Necessary for threshold of 0.5  # add back in
    'event_1399005063.000000',   # add back in 
    #'event_1399022424.000000',
    #'event_1399085885.000000',
    #'event_1399210049.000000',
    #'event_1399255111.000000',
    #'event_1399194406.000000',
    #'event_1398779196.000000',
    #'event_1398089719.000000',
    #'event_1397844188.000000',
    #'event_1397679085.000000',
    #'event_1398659390.000000',
    #'event_1398932686.000000',
    #'event_1398974450.000000',
}

#########################################

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--templates', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--template-windows', type=Path, required=True)
    return parser.parse_args()

def sliding_window(data, signal_duration, segment_length, overlap_length, sample_rate, ):
    
    """
    Splits a signal into overlapping windows 

    Parameters
    ----------
    data: array-like
        The signal that you want to split into sections 
    
    signal_duration: float
        The duration of the entire signal, in seconds.

    segment_length: float
        The desired length of each window, in seconds. 

    overlap_length: float
        The desired overlap between consecutive windows, in seconds. 

    sample_rate: float 
        The sample rate of the signal, in Hz. 

    """
    data_size = int(signal_duration*sample_rate)                         
    segment_size = int(segment_length*sample_rate)                          
    overlap_size = int(overlap_length*sample_rate)  
    step = int(segment_size - overlap_size)                                    
    num_windows = int((data_size-segment_size)/(segment_size-overlap_size)) 

    #create the indices to split the signal into overlapping chunks 
    start_indices = []                                 
    end_indices = [] 
    for n in range(0, num_windows+1, 1): 
        start_index = 0 + n*step 
        start_indices.append(start_index) 
        end_index = segment_size + n*step 
        end_indices.append(end_index) 
    start_indices = np.array(start_indices)
    end_indices = np.array(end_indices)
    #print(start_indices)
    #print(end_indices)

    #split the signal into overlapping chunks 
    chunks = []
    for i in range(len(start_indices)): 
        chunk = data[start_indices[i]:end_indices[i]]
        chunks.append(chunk)

    return chunks, segment_size 

def corr(data1, data2, dt, restrict_to_trigger=True):
    data1 = np.asarray(data1, dtype=np.float64)
    data2 = np.asarray(data2, dtype=np.float64)

    restriction_start = 0
    if restrict_to_trigger:
        sample_rate = 1.0 / dt
        restriction_start = int(round(8 * sample_rate))
        restriction_end = int(round(10 * sample_rate))
        data1 = data1[restriction_start:restriction_end]

    segment_size = int(round(0.1 * 1.0 / dt))
    step = int(round(0.01/dt))

    if len(data2) != segment_size:
        raise ValueError(
            f"Fixed template must contain 0.1 s: expected "
            f"{segment_size} samples, got {len(data2)}"
        )

    if len(data1) < segment_size:
        return 0.0, None

    data1_windows = [
        data1[start:start + segment_size]
        for start in range(
            0,
            len(data1) - segment_size + 1,
            step,
        )
    ]
    data1_windows = np.asarray(data1_windows, dtype=np.float64)

    event_norms = np.linalg.norm(data1_windows, axis=1)
    template_norm = np.linalg.norm(data2)

    valid_windows = (
        (event_norms != 0)
        & (template_norm != 0)
    )
    if not np.any(valid_windows):
        return 0.0, None

    data1_windows = data1_windows[valid_windows]
    data1_windows /= np.linalg.norm(
        data1_windows,
        axis=1,
        keepdims=True,
    )

    normalized_template = data2 / template_norm

    fft1 = np.fft.rfft(data1_windows, axis=1, n=segment_size)
    fft2 = np.fft.rfft(normalized_template, n=segment_size)

    correlations = np.fft.irfft(
        fft1 * np.conjugate(fft2),
        axis=1,
        n=segment_size,
    )

    valid_indices = np.flatnonzero(valid_windows)
    event_window_offset, lag_index = np.unravel_index(
        np.argmax(np.abs(correlations)),
        correlations.shape,
    )
    event_window_index = valid_indices[event_window_offset]

    event_window_start = (
        restriction_start
        + event_window_index * step
    )

    window_indices = {
        "event": {
            "start": int(event_window_start),
            "end": int(event_window_start + segment_size),
        },
        "template": {
            "start": 0,
            "end": int(segment_size),
        },
        "lag": int(lag_index),
    }

    return (
        float(np.max(np.abs(correlations))),
        window_indices,
    )

####################################################################

def main(args):
    template_windows = json.loads(args.template_windows.read_text())
    selected_events = {}

    for prepared in iter_prepared_events(
        args.templates,
        channel_name="calib_highpass",
        whiten=True,
        event_names=selected_names,
    ):
        selection = template_windows[prepared["name"]]
        start_s = float(selection["start_s"])
        end_s = float(selection["end_s"])

        dt = prepared["dt"]
        segment_size = int(round(0.1 / dt))
        start_gps = prepared["event_gps"] + start_s
        end_gps = prepared["event_gps"] + end_s
        gps_start = prepared["gps"][0]

        start_idx = int(round((start_gps - gps_start) / dt))
        end_idx = int(round((end_gps - gps_start) / dt))

        prepared["strain"] = prepared["strain"][start_idx:end_idx][:segment_size]
        selected_events[prepared["name"]] = prepared

    missing_names = selected_names - selected_events.keys()
    if missing_names:
        raise ValueError(f"Selected events not found: {missing_names}")

    matches = {}

    for event_data in iter_prepared_events(
        args.data,
        channel_name="calib_highpass",
        whiten=True,
    ):
        event_name = event_data["name"]
        best_match = None
        best_correlation = -np.inf

        for selected_name, selected_event in selected_events.items():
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
                    "correlation": float(correlation),
                    "event_window": window_indices["event"],
                    "template_window": window_indices["template"],
                    "lag": window_indices["lag"],
                }

        if best_correlation >= threshold:
            matches[event_name] = best_match

    results = {
        "templates": sorted(selected_names),
        "glitch_names": sorted(matches),
        "matches": [matches[name] for name in sorted(matches)],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))

if __name__ == '__main__':
    main(parse_args())

