from urllib.parse import urlparse

import numpy as np
import pandas as pd
from gwtrigfind import find_trigger_files
from gwpy.table import EventTable

channel = "H1:GDS-CALIB_STRAIN"
etg = "Omicron"

window_start = 2.0
window_end = 2.0
snr_threshold = 50

gps_times =  [1396742418, 1422057618] #O4c [1422118818, 1447459218]
start, stop = gps_times[0], gps_times[-1]

files = find_trigger_files(
    channel,
    etg,
    int(start - window_start),
    int(stop + window_end),
)

# Key each trigger by its measured properties so duplicate rows in
# overlapping files are also written only once.
unique_results = {}
seen_paths = set()

for fname in files:
    path = urlparse(fname).path
    if path in seen_paths:
        continue
    seen_paths.add(path)

    triggers = EventTable.read(path, path="triggers")
    times = np.asarray(triggers["time"], dtype=float)
    snrs = np.asarray(triggers["snr"], dtype=float)

    rows_by_gps = {}
    for row_index in np.flatnonzero(snrs >= snr_threshold):
        trigger_time = times[row_index]

        # Find integer GPS seconds whose windows contain this trigger.
        first_gps = max(start, int(np.floor(trigger_time - window_end)) + 1)
        last_gps = min(stop, int(np.floor(trigger_time + window_start)))

        for gps in range(first_gps, last_gps + 1):
            if (trigger_time >= gps - window_start
                    and trigger_time < gps + window_end):
                rows_by_gps.setdefault(gps, []).append(row_index)

    for gps, row_indices in rows_by_gps.items():
        nearby = triggers[row_indices]
        distances = np.abs(np.asarray(nearby["time"], dtype=float) - gps)
        candidates = nearby[np.argsort(distances)[:5]]
        best = candidates[np.argmax(np.asarray(candidates["snr"], dtype=float))]

        key = tuple(float(best[name]) for name in (
            "time", "frequency", "tstart", "tend",
            "fstart", "fend", "snr", "q", "amplitude", "phase",
        ))
        distance = abs(float(best["time"]) - gps)

        result = {
            "gps_time": f"{gps:.2f}",
            "trigger_time": int(best["time"]),
            "frequency": float(best["frequency"]),
            "tstart": best["tstart"],
            "tend": best["tend"],
            "fstart": best["fstart"],
            "fend": best["fend"],
            "snr": float(best["snr"]),
            "q": float(best["q"]),
            "amplitude": float(best["amplitude"]),
            "phase": float(best["phase"]),
        }

        previous = unique_results.get(key)
        if previous is None or (distance, gps) < previous["_rank"]:
            result["_rank"] = (distance, gps)
            unique_results[key] = result

results = [
    {key: value for key, value in row.items() if key != "_rank"}
    for row in unique_results.values()
]
results.sort(key=lambda row: (row["gps_time"], row["trigger_time"]))

df = pd.DataFrame(results)
print(f"Found {len(df)} unique selected Omicron triggers")
df.to_csv("omicron_triggers_O4b_LHO.csv", index=False)
print(df.head())