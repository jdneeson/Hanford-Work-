import numpy as np 
import os 
from gwpy.timeseries import TimeSeries, TimeSeriesDict

os.environ["NDS2_CLIENT_ALLOW_DATA_ON_TAPE"] = '1'

def get_duty_cycle(
    start_gps,
    end_gps,
    *,
    host='nds-1.dcs.ligo-wa.caltech.edu',
    port=31200,
    chunk_seconds=3600,
):
    """Return duty cycle as a percentage for a given gps interval."""
    on_samples = 0
    valid_samples = 0
    requested_samples = 0
    cursor = float(start_gps)

    while cursor < end_gps:
        chunk_end = min(cursor + chunk_seconds, end_gps)

        state = TimeSeries.get(
            "H1:GRD-IFO_OK",
            cursor,
            chunk_end,
            host=host,
            port=port,
            pad=np.nan,
        )
        values = np.asarray(state.value, dtype=np.float64)
        requested_samples += values.size

        valid = np.isfinite(values)
        valid_values = values[valid]

        if not np.all(np.isclose(valid_values, 0) | np.isclose(valid_values, 1)):
            raise ValueError(
                "H1:GRD-IFO_OK contains values other than 0, 1, or missing data"
            )

        valid_samples += valid_values.size
        on_samples += np.count_nonzero(np.isclose(valid_values, 1))
        cursor = chunk_end

    if requested_samples == 0:
        raise ValueError("No observing-state samples were returned")

    duty_percent = (
        100 * on_samples / valid_samples
        if valid_samples
        else float("nan")
    )
    return duty_percent
    



