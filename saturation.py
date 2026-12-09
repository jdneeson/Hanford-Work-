from gwpy.timeseries import TimeSeriesDict
from gwpy.timeseries import TimeSeries
import matplotlib.pyplot as plt
import argparse
import numpy as np
import pandas as pd
from pathlib import Path


#
# EXAMPLE:   python esd_saturation_etmGlitchFromCsv.py -c 1 -i locklossTimesETMShorterTest.csv
#
# For questions, ask sukanta@wsu.edu
# 

# ============================================================
# USER SETTINGS
# ============================================================

# Percentage threshold for identifying a rise
RISE_THRESHOLD = 0.01  # 1%

# Fraction of samples used to estimate initial baseline
BASELINE_FRACTION = 0.20

# Search region: central portion of each snippet
SEARCH_START = 0.20
SEARCH_END = 0.80

# Absolute threshold for near-zero baselines.
# Set this in the same units as your strain data.
# Increase it if the baseline is zero or nearly zero.
ABSOLUTE_RISE_FLOOR = 0.0

# If files have two columns, use the second column as strain.
# For one-column files, the only column is used.
STRAIN_COLUMN = -1


#channel = "H1:GDS-CALIB_STRAIN"
#channel = "H1:FEC-88_DAC_OVERFLOW_ACC_1_1" #"L1:GDS-CALIB_STRAIN"
channel = "H1:FEC-88_DAC_OVERFLOW_1_1"
#channel = "H1:SUS-ETMX_L2_MASTER_OUT_UL_DQ"
# glitch times:
#event_list = [1447663211,1440833271,1438709178,1446642040]
#[1447663211,1447428963,1446642040,1446288578,1444828709,1441147460,1440833271,1440448659,1440210573,1439621667,1438709178]
# [1447663211,1447428963]
#,1446642040,1446288578,1444828709,1441147460,1440833271,1440448659,1440210573,1439621667,1438709178] 
#duration = pre_lockloss_ctr_secs


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

# Set up the command-line argument parser
parser = argparse.ArgumentParser(description="Read in a single-columned CSV file.")
parser.add_argument('-i', "--filepath", type=str, help="The path to the CSV file you want to read")
parser.add_argument(
    "-c", "--column", 
    type=int, 
    default=0, 
    help="Index of the column to read (0-based, default: 0)"
)
# Optional output argument with a fallback default name
parser.add_argument(
    "-o", "--output",
    type=str,
    default="output_array.csv",
    help="Path to save the output CSV file (default: output_array.csv)"
)


# ============================================================
# DETECT A RISE
# ============================================================

def classify_snippet(strain):

    n = len(strain)

    # Initial baseline region
    baseline_end = max(1, int(BASELINE_FRACTION * n))

    baseline_data = strain[:baseline_end]

    # Robust estimate of initial strain
    baseline = np.median(baseline_data)

    # Central region in which to search for a rise
    search_start = int(SEARCH_START * n)
    search_end = int(SEARCH_END * n)

    middle_data = strain[search_start:search_end]

    if len(middle_data) == 0:
        raise ValueError("Empty search region")

    # Maximum strain in the middle region
    maximum = np.max(middle_data)

    # Absolute upward increase relative to baseline
    rise = maximum - baseline

    # Percentage rise relative to the initial baseline
    if abs(baseline) > 0:
        fractional_rise = rise / abs(baseline)
    else:
        fractional_rise = np.nan

    # Required absolute increase
    threshold = max(
        RISE_THRESHOLD * abs(baseline),
        ABSOLUTE_RISE_FLOOR
    )

    # Classification
    is_rise = rise > threshold

    return {
        "baseline": baseline,
        "maximum_middle": maximum,
        "absolute_rise": rise,
        "fractional_rise_percent": (
            100 * fractional_rise
            if np.isfinite(fractional_rise)
            else np.nan
        ),
        "threshold": threshold,
        "classification": "RISE" if is_rise else "FLAT"
    }




# ============================================================
# ANALYZE ALL SNIPPETS
# ============================================================

rise_subset = []
flat_subset = []
results = []

# Read a single column from CSV file of input times, automatically handling missing values
# usecols can take an index (e.g., 1 for the second column)
# event_list = np.genfromtxt('data.csv', delimiter=',', usecols=1, skip_header=1, filling_values=0)

args = parser.parse_args()

try:
    # Read the CSV column, handling missing or non-numeric values
    event_list = np.genfromtxt(
        args.filepath,
        #delimiter=',',
        #usecols=args.column,
        skip_header=1,         # Skips the header row
        filling_values=np.nan  # Replaces invalid/missing entries with NaN
    )

    print(f"Successfully loaded column {args.column} from '{args.filepath}':")
    print(event_list)

except FileNotFoundError:
    print(f"Error: The file '{args.filepath}' could not be found.")
except Exception as e:
    print(f"An error occurred: {e}")




# center the data 16s before lockloss times above
for event in event_list:
    chunk_center = event 
    chunk_start = event - 4 # 2 # 4
    chunk_end = event + 4 # 2 # 4
    data = TimeSeries.get(channel, chunk_start, chunk_end, host="nds.ligo.caltech.edu", verbose=True)
    #white = data.whiten().crop(chunk_start, chunk_end)
    
    # Check if there is an abrupt rise in the EDS channel:
    result = classify_snippet(data)

    if result["classification"] == "RISE":
        rise_subset.append(event)
    else:
        flat_subset.append(event)
  
    print(event)

    results.append({
        "GPS": event,
        "number_of_samples": len(data),
        **result
    })

    print(
        f"GPS {event}: {result['classification']} | "
        f"Rise = {result['fractional_rise_percent']:.3f}%"
        if np.isfinite(result["fractional_rise_percent"])
        else f"GPS {event}: {result['classification']} | "
                 f"Baseline approximately zero"
        )



# ============================================================
# OUTPUT
# ============================================================

print("\n======================================")
print("CLASSIFICATION SUMMARY")
print("======================================")

print(f"Total analyzed: {len(results)}")
print(f"Rise subset:    {len(rise_subset)}")
print(f"Flat subset:    {len(flat_subset)}")

# Save GPS lists
np.savetxt(
    "rise_subset.txt",
    rise_subset,
    fmt="%.2f"
)

np.savetxt(
    "flat_subset.txt",
    flat_subset,
    fmt="%.2f"
)

# Save detailed diagnostic table
df = pd.DataFrame(results)
df.to_csv("classification_results.csv", index=False)

print("\nOutput files:")