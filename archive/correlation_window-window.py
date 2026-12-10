import json

import matplotlib.pyplot as plt
import numpy as np
from gwpy.timeseries import TimeSeries

from load_data import iter_events, load_event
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


DATA_FILE = 'data/O4b_glitches_test.h5'
threshold = 0.8   # ~0.5 for 0 false negatives, ~0.8 for no false positives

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
    return parser.parse_args()

def whiten(data, dt):
    data = TimeSeries(data, sample_rate = 1/dt) # Needs to be a timeseries to use whiten method 
    white_data = data.whiten(4, 2, fduration=4, method='median', window='hann')
    return white_data

def prepare_event(event):
    channel = event['channels']['calib_highpass']
    dt = event['channels']['calib']['dt']
    strain = whiten(channel['values'], dt)

    return {
        'name' : event['name'],
        'strain' : strain,
        'dt' : dt,
    }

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
    '''
    Calculates maximum correlation between sliding .5s windows of each event 
    '''

    data1 = np.asarray(data1, dtype=np.float64)
    data2 = np.asarray(data2, dtype=np.float64)

    if restrict_to_trigger:
    # Restrict to 2s after the trigger 
        start_idx = int(8 * 1/dt)      # Currently hardcoded for convenience 
        end_idx = int(10 * 1/dt) 
        data1 = data1[start_idx:end_idx]
        data2 = data2[start_idx:end_idx]

    # Break each event into sliding windows with specified overlap, before normalisation because they are normalised separately 
    data1_windows, segment_size = sliding_window(data1, 2, 0.5, 0.48, 1/dt) 
    data2_windows, segment_size = sliding_window(data2, 2, 0.5, 0.48, 1/dt)
    data1_windows = np.asarray(data1_windows, dtype=np.float64)
    data2_windows = np.asarray(data2_windows, dtype=np.float64)

    '''
    data1 = data1 / np.linalg.norm(data1)
    data2 = data2 / np.linalg.norm(data2) 

    if data1.shape != data2.shape:
        raise ValueError('data1 and data2 must have the same shape')

    n = data1.size

    #if n == 0 or n & (n - 1):
    #    raise ValueError('input length must be a power of two')

    fftlength = n 

    fft1 = np.fft.rfft(data1)
    fft2 = np.fft.rfft(data2)

    # Multiplication by the complex conjugate gives the correlation.
    ans = np.fft.irfft(fft1 * np.conjugate(fft2), n=fftlength)
    old_peak = (np.max(abs(ans)))
    '''

    # Normalise each window independently
    data1_windows /= np.linalg.norm(data1_windows, axis=1, keepdims=True) 
    data2_windows /= np.linalg.norm(data2_windows, axis=1, keepdims=True) 

    # Shape: (num_windows, freq_bin)
    fft1 = np.fft.rfft(data1_windows, axis=1, n=segment_size)
    fft2 = np.fft.rfft(data2_windows, axis=1, n=segment_size) 

    # Broadcast to (fft1_windows, fft2_windows, freq_bin)
    products = (fft1[:, np.newaxis, :] * np.conjugate(fft2[np.newaxis, :, :]))

    # Calculate all cross-correlations in vectorised fashion
    correlations = np.fft.irfft(products, axis=2, n=segment_size) 

    flat_index = np.argmax(np.abs(correlations))
    event_window_index, template_window_index, lag_index = np.unravel_index(flat_index, correlations.shape)
    
    # Maximum over fft1 windows, fft2 windows, and correlation lag 
    new_peak = np.max(np.abs(correlations))

    step = segment_size - int(0.48 * 1/dt)
    event_window_start = int(event_window_index * step)
    window_duration = 0.5

    window_indices.update({
        "event_window_start": event_window_start,
        "event_window_end": event_window_start + segment_size,
    })

    return new_peak, window_indices

####################################################################

def main(args):

    selected_events = {}

    # Pre-load only the selected events that will be compared against all other events 
    for event in iter_events(args.templates):
        if event['name'] in selected_names:
            selected_events[event['name']] = prepare_event(event) 

    missing_names = selected_names - selected_events.keys()
    if missing_names:
        raise ValueError(f'Selected events not found: {missing_names}') 

    events_that_pass = set()

    # Load and analyse the events that will only be used once one at a time using the iter_events() generator
    for event in iter_events(args.data):
        event_name = event['name'] 
    
        if event_name in selected_events:
            event_data = selected_events[event_name]
        else:
            event_data = prepare_event(event) 

        new_passed = False
        for selected_name, selected_event in selected_events.items():
            correlation, window_indices = corr(
                event_data['strain'],
                selected_event['strain'],
                event_data['dt'],
            )

            if correlation >= threshold: 
                new_passed = True 
                break

        if new_passed:
            events_that_pass.add(event_name)

    results = {
        "templates": sorted(selected_names),
        "glitch_names": sorted(events_that_pass),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)  
    args.output.write_text(json.dumps(results, indent=2))

if __name__ == '__main__':
    main(parse_args())
