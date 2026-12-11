"""Reusable helpers for fetching and reading event data."""

from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Union

import h5py
import numpy as np
from gwpy.timeseries import TimeSeries, TimeSeriesDict
from scipy import signal
import json 

import logging 
import random 
import time 


DEFAULT_DATA_FILE = "data/O4b_glitches_test.h5"
PathLike = Union[str, Path]

logger = logging.getLogger(__name__)

NDS_FETCH_ATTEMPTS = 4  # Includes the first attempt

def is_transient_nds_error(exc):
    '''diagnose transient nds failures'''
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True

    message = str(exc).lower()
    return any(marker in message for marker in (
        "timed out",
        "timeout",
        "read_server_response_wait",
        "failed to establish a connection",
        "connection reset",
        "connection refused",
    ))


def whiten_timeseries(
    data,
    sample_rate: float,
    *,
    t0: float,
    fftlength: float = 4,
    overlap: float = 2,
    fduration: float = 4,
    method: str = "median",
    window: str = "hann",
) -> TimeSeries:
    """Whiten samples while preserving their GPS time axis."""
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive and finite")

    series = TimeSeries(data, t0=t0, sample_rate=sample_rate)
    return series.whiten(
        fftlength,
        overlap,
        fduration=fduration,
        method=method,
        window=window,
    )

def prepare_event(
    event: dict,
    *,
    channel_name: str,
    whiten: bool,
    whitening_fftlength: float = 4,
    whitening_overlap: float = 2,
    whitening_fduration: float = 4,
    whitening_method: str = "median",
    whitening_window: str = "hann",
) -> dict:
    """Select a channel and return a consistent analysis-ready dictionary of the event."""
    try:
        channel = event["channels"][channel_name]
    except KeyError:
        raise KeyError(
            "Event {!r} has no {!r} channel".format(event["name"], channel_name)
        ) from None

    values = np.asarray(channel["values"], dtype=np.float64)
    gps = np.asarray(channel["gps"], dtype=np.float64)

    if values.ndim != 1 or gps.ndim != 1 or values.size != gps.size:
        raise ValueError("Channel values and GPS must be equal-length 1D arrays")
    if values.size < 2:
        raise ValueError("Channel has too few samples")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(gps)):
        raise ValueError("Channel values and GPS must be finite")

    dt = float(channel.get("dt", np.median(np.diff(gps))))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Channel sample interval must be positive and finite")

    if whiten:
        series = whiten_timeseries(
            values,
            sample_rate=1.0 / dt,
            t0=float(gps[0]),
            fftlength=whitening_fftlength,
            overlap=whitening_overlap,
            fduration=whitening_fduration,
            method=whitening_method,
            window=whitening_window,
        )
        values = np.asarray(series.value, dtype=np.float64)
        gps = np.asarray(series.times.value, dtype=np.float64)

    return {
        "name": event["name"],
        "event_gps": event["event_gps"],
        "strain": values,
        "gps": gps,
        "dt": dt,
        "source_channel": channel_name,
        "whitened": whiten,
    }


def save_event_data(filename: PathLike, event_data: dict) -> str:
    """Save one event using the shared HDF5 event layout."""
    event_gps = float(event_data["event_gps"])
    event_name = event_data.get(
        "name",
        "event_{:.6f}".format(event_gps),
    )

    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, "a") as archive:
        events = archive.require_group("events")

        if event_name in events:
            del events[event_name]

        event = events.create_group(event_name)
        event.attrs["event_gps"] = event_gps
        event.attrs["window_start"] = float(event_data["window_start"])
        event.attrs["window_end"] = float(event_data["window_end"])
        event.attrs["ifo"] = str(event_data.get("ifo", ""))

        channels = event.create_group("channels")
        for channel_name, channel_data in event_data["channels"].items():
            values = np.asarray(channel_data["values"])
            gps = np.asarray(channel_data["gps"], dtype=np.float64)

            if values.ndim != 1 or gps.ndim != 1 or values.size != gps.size:
                raise ValueError(
                    "{}: values and gps must be equal-length 1D arrays"
                    .format(channel_name)
                )

            channel = channels.create_group(channel_name)
            channel.create_dataset(
                "data",
                data=values,
                compression="gzip",
                compression_opts=4,
            )
            channel.create_dataset(
                "gps",
                data=gps,
                compression="gzip",
                compression_opts=4,
            )
            channel.attrs["name"] = str(
                channel_data.get("name", channel_name)
            )
            channel.attrs["size"] = values.size

            if "dt" in channel_data:
                channel.attrs["dt"] = float(channel_data["dt"])

    return event_name


def load_data(
    gps_times: Iterable[float],
    channel: str,
    output_file: PathLike,
    host: str,
    port: int = 31200,
    window_size: float = 16.0,
    channel_name: Optional[str] = None,
    ifo: Optional[str] = None,
    highpass_hz: Optional[float] = None,
    pad: float = float("-inf"),
) -> List[str]:
    """Fetch data around provided GPS times and save it to an event-layout HDF5 file.

    Raw data is stored under ``channel_name``. If ``highpass_hz`` is set,
    filtered data is stored under ``<channel_name>_highpass``. If ``whiten``
    is true, the processed data is also stored with a ``_whitened`` suffix.

    ``channel`` is the full NDS channel name, such as
    ``H1:GDS-CALIB_STRAIN``. By default, the HDF5 channel key is the part
    after the IFO prefix; pass ``channel_name`` to choose a different key.
    """
    if not channel or not channel.strip():
        raise ValueError("channel must be a non-empty NDS channel name")
    if not host:
        raise ValueError("host must be provided")
    if not np.isfinite(window_size) or window_size <= 0:
        raise ValueError("window_size must be positive and finite")
    if highpass_hz is not None and (
        not np.isfinite(highpass_hz) or highpass_hz <= 0
    ):
        raise ValueError("highpass_hz must be positive and finite, or None")

    channel_parts = channel.split(":", 1)
    inferred_ifo = channel_parts[0] if len(channel_parts) == 2 else ""
    storage_name = channel_name or (
        channel_parts[1] if len(channel_parts) == 2 else channel
    )
    detector = ifo if ifo is not None else inferred_ifo

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    event_names = []

    for gps_time in gps_times:
        event_gps = float(np.floor(float(gps_time)))
        start = event_gps - window_size / 2
        end = event_gps + window_size / 2

        for attempt in range(1, NDS_FETCH_ATTEMPTS + 1):
            try:
                fetched = TimeSeriesDict.get(
                    [channel],
                    start,
                    end,
                    host=host,
                    port=port,
                    pad=pad,
                )[channel]
                break
            except Exception as exc:
                if (
                    not is_transient_nds_error(exc)
                    or attempt == NDS_FETCH_ATTEMPTS
                ):
                    raise

                delay = 2 ** attempt + random.uniform(0, 1)
                logger.warning(
                    "NDS2 fetch failed for GPS %.3f; retrying in %.1f s "
                    "(attempt %d/%d): %s",
                    event_gps,
                    delay,
                    attempt,
                    NDS_FETCH_ATTEMPTS,
                    exc,
                )
                time.sleep(delay)

        values = np.asarray(fetched.value)
        gps = np.asarray(fetched.times.value, dtype=np.float64)
        dt = float(fetched.dt.value)

        event_channels = {
            storage_name: {
                "values": values,
                "gps": gps,
                "dt": dt,
                "name": channel,
            }
        }

        processed_values = values
        processed_gps = gps
        processed_name = storage_name

        if highpass_hz is not None:
            sample_rate = 1.0 / dt
            if highpass_hz >= sample_rate / 2:
                raise ValueError(
                    "highpass_hz must be below the channel Nyquist frequency"
                )

            sos = signal.butter(
                4,
                highpass_hz,
                btype="highpass",
                output="sos",
                fs=sample_rate,
            )
            processed_values = signal.sosfilt(sos, values)

            # Discard the initial filter transient, as the original loader did.
            discard = min(int(0.1 / dt), processed_values.size)
            processed_values = processed_values[discard:]
            processed_gps = gps[discard:]
            processed_name = storage_name + "_highpass"

            event_channels[processed_name] = {
                "values": processed_values,
                "gps": processed_gps,
                "dt": dt,
                "name": channel,
            }

        event_data = {
            "name": "event_{:.6f}".format(event_gps),
            "event_gps": event_gps,
            "window_start": start,
            "window_end": end,
            "ifo": detector,
            "channels": event_channels,
        }
        event_names.append(save_event_data(output_path, event_data))

    return event_names


def _read_event(archive: h5py.File, event_name: str) -> dict:
    """Read one event from an open HDF5 archive."""
    event = archive["events"][event_name]
    event_data = {
        "name": event_name,
        "event_gps": event.attrs["event_gps"],
        "window_start": event.attrs["window_start"],
        "window_end": event.attrs["window_end"],
        "ifo": event.attrs.get("ifo", ""),
        "channels": {},
    }

    for channel_name, channel in event["channels"].items():
        channel_data = {
            "values": channel["data"][:],
            "gps": channel["gps"][:],
            "name": channel.attrs.get("name", channel_name),
        }
        if "dt" in channel.attrs:
            channel_data["dt"] = channel.attrs["dt"]

        event_data["channels"][channel_name] = channel_data

    return event_data


def _event_files(filename: PathLike) -> List[Path]:
    ''' Returns sorted .h5 files from a directory '''
    source = Path(filename)
    return sorted(source.glob("*.h5")) if source.is_dir() else [source]

def iter_events(
    filename: PathLike = DEFAULT_DATA_FILE,
    event_names: Optional[Iterable[str]] = None,
    start_gps: Optional[float] = None,
    end_gps: Optional[float] = None,
) -> Iterator[dict]:
    """Read events from an HDF5 file or shard directory.

    Optional GPS bounds filter by each event's stored event_gps, inclusive.
    Events outside the range are skipped before their waveform arrays are read.
    """
    if start_gps is not None:
        start_gps = float(start_gps)
        if not np.isfinite(start_gps):
            raise ValueError("start_gps must be finite")

    if end_gps is not None:
        end_gps = float(end_gps)
        if not np.isfinite(end_gps):
            raise ValueError("end_gps must be finite")

    if start_gps is not None and end_gps is not None and start_gps > end_gps:
        raise ValueError("start_gps must be less than or equal to end_gps")

    remaining = None if event_names is None else set(event_names)
    if remaining is not None and not remaining:
        return

    seen = set()

    for path in _event_files(filename):
        with h5py.File(path, "r") as archive:
            if "events" not in archive:
                continue

            events = archive["events"]
            for event_name in events:
                if remaining is not None and event_name not in remaining:
                    continue

                event_gps = float(events[event_name].attrs["event_gps"])
                if start_gps is not None and event_gps < start_gps:
                    continue
                if end_gps is not None and event_gps > end_gps:
                    continue

                if event_name in seen:
                    continue
                seen.add(event_name)

                if remaining is not None:
                    remaining.remove(event_name)

                yield _read_event(archive, event_name)

        if remaining is not None and not remaining:
            break

def iter_prepared_events(
    filename: PathLike,
    *,
    channel_name: str,
    whiten: bool,
    event_names: Optional[Iterable[str]] = None,
    start_gps: Optional[float] = None,
    end_gps: Optional[float] = None,
    whitening_fftlength: float = 4,
    whitening_overlap: float = 2,
    whitening_fduration: float = 4,
    whitening_method: str = "median",
    whitening_window: str = "hann",
) -> Iterator[dict]:
    """Read events in a GPS range and prepare them consistently for analysis."""
    for event in iter_events(
        filename,
        event_names=event_names,
        start_gps=start_gps,
        end_gps=end_gps,
    ):
        yield prepare_event(
            event,
            channel_name=channel_name,
            whiten=whiten,
            whitening_fftlength=whitening_fftlength,
            whitening_overlap=whitening_overlap,
            whitening_fduration=whitening_fduration,
            whitening_method=whitening_method,
            whitening_window=whitening_window,
        )

def iter_event_metadata(
    filename: PathLike,
    *,
    event_names: Optional[Iterable[str]] = None,
    start_gps: Optional[float] = None,
    end_gps: Optional[float] = None,
) -> Iterator[dict]:
    """Yield event names and GPS times from an HDF5 file or shard directory."""
    remaining = None if event_names is None else set(event_names)
    seen = set()

    for path in _event_files(filename):
        with h5py.File(path, "r") as archive:
            if "events" not in archive:
                continue

            for name, event in archive["events"].items():
                if remaining is not None and name not in remaining:
                    continue

                event_gps = float(event.attrs["event_gps"])
                if start_gps is not None and event_gps < start_gps:
                    continue
                if end_gps is not None and event_gps > end_gps:
                    continue
                if name in seen:
                    continue

                seen.add(name)
                if remaining is not None:
                    remaining.remove(name)

                yield {"name": name, "event_gps": event_gps}

        if remaining is not None and not remaining:
            break


def load_event(
    event_name: str,
    filename: PathLike = DEFAULT_DATA_FILE,
) -> dict:
    """Load one event from an HDF5 file or directory of shards."""
    for path in _event_files(filename):
        with h5py.File(path, "r") as archive:
            if "events" in archive and event_name in archive["events"]:
                return _read_event(archive, event_name)

    raise KeyError(
        "Event {!r} was not found in {}".format(event_name, filename)
    )


def get_event_names(
    filename: PathLike = DEFAULT_DATA_FILE,
) -> List[str]:
    """Return sorted unique event names from an HDF5 file or shard directory."""
    return sorted({event["name"] for event in iter_events(filename)})

def select_event_names(
    metrics_file: PathLike,
    *,
    metric: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> set[str]:
    """Return event names whose finite metric values lie within inclusive bounds."""
    if minimum is None and maximum is None:
        raise ValueError("Specify at least one of minimum or maximum")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("minimum must be less than or equal to maximum")

    with h5py.File(metrics_file, "r") as archive:
        group = archive["metrics/xoptimalsnr"]
        if metric not in group:
            raise KeyError(f"Metric {metric!r} not found in {metrics_file}")

        raw_names = group["event_name"][:]
        values = np.asarray(group[metric][:], dtype=np.float64)

    if len(raw_names) != len(values):
        raise ValueError("event_name and metric datasets have different lengths")

    names = [
        name.decode("utf-8") if isinstance(name, bytes) else str(name)
        for name in raw_names
    ]

    mask = np.isfinite(values)
    if minimum is not None:
        mask &= values >= minimum
    if maximum is not None:
        mask &= values <= maximum

    return {name for name, keep in zip(names, mask) if keep}

def select_lockloss_event_names(
    association_file: PathLike,
    *,
    within_seconds: Optional[float] = None,
) -> set[str]:
    """Return event names associated with a subsequent lockloss.

    If within_seconds is given, select events with a positive delay strictly
    less than that threshold. Otherwise, use each record's saved
    ``lockloss_associated`` flag.
    """
    if within_seconds is not None and (
        not np.isfinite(within_seconds) or within_seconds <= 0
    ):
        raise ValueError("within_seconds must be positive and finite")

    with Path(association_file).open(encoding="utf-8") as file:
        data = json.load(file)

    selected = set()
    for row in data["events"]:
        if within_seconds is None:
            associated = row["lockloss_associated"]
        else:
            delay = row.get("delay_seconds")
            associated = (
                delay is not None
                and np.isfinite(delay)
                and 0 < delay < within_seconds
            )

        if associated:
            selected.add(row["event_name"])

    return selected