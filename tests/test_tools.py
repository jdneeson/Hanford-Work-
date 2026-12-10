from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import tools


def make_event(name="event_100.000000", values=None, gps=None):
    if values is None:
        values = np.array([1.0, 2.0, 3.0])
    if gps is None:
        gps = np.array([100.0, 100.1, 100.2])

    return {
        "name": name,
        "event_gps": 100.0,
        "window_start": 92.0,
        "window_end": 108.0,
        "ifo": "H1",
        "channels": {
            "calib": {
                "values": np.asarray(values),
                "gps": np.asarray(gps),
                "dt": 0.1,
                "name": "H1:TEST_CHANNEL",
            }
        },
    }


def save_test_event(path, name, value):
    event = make_event(
        name=name,
        values=np.full(3, value, dtype=float),
        gps=np.array([100.0, 100.1, 100.2]),
    )
    tools.save_event_data(path, event)


def test_save_and_load_event_round_trip(tmp_path):
    path = tmp_path / "events.h5"
    original = make_event()

    saved_name = tools.save_event_data(path, original)
    loaded = tools.load_event(saved_name, path)

    assert saved_name == original["name"]
    assert loaded["event_gps"] == original["event_gps"]
    assert loaded["ifo"] == original["ifo"]
    np.testing.assert_array_equal(
        loaded["channels"]["calib"]["values"],
        original["channels"]["calib"]["values"],
    )
    np.testing.assert_array_equal(
        loaded["channels"]["calib"]["gps"],
        original["channels"]["calib"]["gps"],
    )


def test_save_event_replaces_existing_event(tmp_path):
    path = tmp_path / "events.h5"
    event = make_event()

    tools.save_event_data(path, event)
    replacement = make_event(values=np.array([9.0, 8.0, 7.0]))
    tools.save_event_data(path, replacement)

    loaded = tools.load_event(event["name"], path)
    np.testing.assert_array_equal(
        loaded["channels"]["calib"]["values"],
        [9.0, 8.0, 7.0],
    )

    with h5py.File(path, "r") as archive:
        assert list(archive["events"]) == [event["name"]]


def test_save_event_rejects_mismatched_values_and_gps(tmp_path):
    path = tmp_path / "events.h5"
    event = make_event()
    event["channels"]["calib"]["gps"] = np.array([100.0, 100.1])

    with pytest.raises(ValueError, match="equal-length 1D arrays"):
        tools.save_event_data(path, event)


def test_iter_events_filters_events_and_uses_first_sorted_shard(tmp_path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()

    save_test_event(shard_dir / "a.h5", "event_100.000000", 1.0)
    save_test_event(shard_dir / "a.h5", "event_101.000000", 2.0)
    save_test_event(shard_dir / "b.h5", "event_100.000000", 9.0)
    save_test_event(shard_dir / "b.h5", "event_102.000000", 3.0)

    events = list(
        tools.iter_events(
            shard_dir,
            event_names={"event_100.000000", "event_102.000000", "missing"},
        )
    )

    assert [event["name"] for event in events] == [
        "event_100.000000",
        "event_102.000000",
    ]
    # a.h5 sorts before b.h5, so its duplicate is used.
    np.testing.assert_array_equal(
        events[0]["channels"]["calib"]["values"],
        [1.0, 1.0, 1.0],
    )


def test_iter_events_with_empty_filter_returns_no_events(tmp_path):
    path = tmp_path / "events.h5"
    save_test_event(path, "event_100.000000", 1.0)

    assert list(tools.iter_events(path, event_names=[])) == []


def test_load_event_missing_name_raises_key_error(tmp_path):
    path = tmp_path / "events.h5"
    with h5py.File(path, "w"):
        pass

    with pytest.raises(KeyError, match="not found"):
        tools.load_event("missing", path)


def test_get_event_names_returns_sorted_unique_names(tmp_path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()

    save_test_event(shard_dir / "a.h5", "event_102.000000", 1.0)
    save_test_event(shard_dir / "b.h5", "event_100.000000", 2.0)
    save_test_event(shard_dir / "b.h5", "event_102.000000", 3.0)

    assert tools.get_event_names(shard_dir) == [
        "event_100.000000",
        "event_102.000000",
    ]


def test_prepare_event_without_whitening_returns_selected_channel():
    event = make_event(
        values=np.array([1.0, 2.0, 3.0]),
        gps=np.array([100.0, 100.1, 100.2]),
    )

    prepared = tools.prepare_event(
        event,
        channel_name="calib",
        whiten=False,
    )

    np.testing.assert_array_equal(prepared["strain"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(prepared["gps"], [100.0, 100.1, 100.2])
    assert prepared["dt"] == pytest.approx(0.1)
    assert prepared["source_channel"] == "calib"
    assert prepared["whitened"] is False


def test_prepare_event_whitening_uses_channel_sample_rate_and_gps(monkeypatch):
    event = make_event(
        values=np.array([1.0, 2.0, 3.0]),
        gps=np.array([100.0, 100.1, 100.2]),
    )
    calls = {}

    def fake_whiten(data, sample_rate, **kwargs):
        calls["data"] = np.asarray(data)
        calls["sample_rate"] = sample_rate
        calls.update(kwargs)
        return SimpleNamespace(
            value=np.array([10.0, 20.0]),
            times=SimpleNamespace(value=np.array([100.1, 100.2])),
        )

    monkeypatch.setattr(tools, "whiten_timeseries", fake_whiten)

    prepared = tools.prepare_event(
        event,
        channel_name="calib",
        whiten=True,
    )

    np.testing.assert_array_equal(calls["data"], [1.0, 2.0, 3.0])
    assert calls["sample_rate"] == pytest.approx(10.0)
    assert calls["t0"] == pytest.approx(100.0)
    np.testing.assert_array_equal(prepared["strain"], [10.0, 20.0])
    np.testing.assert_array_equal(prepared["gps"], [100.1, 100.2])
    assert prepared["whitened"] is True


@pytest.mark.parametrize(
    ("event", "channel_name", "message"),
    [
        (make_event(), "missing", "no .* channel"),
        (
            make_event(values=np.array([1.0, 2.0]), gps=np.array([100.0])),
            "calib",
            "equal-length",
        ),
        (
            make_event(values=np.array([1.0]), gps=np.array([100.0])),
            "calib",
            "too few samples",
        ),
        (
            make_event(values=np.array([1.0, np.nan]), gps=np.array([100.0, 100.1])),
            "calib",
            "must be finite",
        ),
    ],
)
def test_prepare_event_rejects_invalid_input(event, channel_name, message):
    with pytest.raises((KeyError, ValueError), match=message):
        tools.prepare_event(
            event,
            channel_name=channel_name,
            whiten=False,
        )


def test_iter_prepared_events_prepares_filtered_events(tmp_path):
    path = tmp_path / "events.h5"
    tools.save_event_data(path, make_event())

    events = list(
        tools.iter_prepared_events(
            path,
            channel_name="calib",
            whiten=False,
            event_names={"event_100.000000"},
        )
    )

    assert len(events) == 1
    assert events[0]["name"] == "event_100.000000"
    assert events[0]["whitened"] is False


def make_fetched_series(start, end, sample_rate=256):
    count = int(round((end - start) * sample_rate))
    gps = start + np.arange(count) / sample_rate
    values = np.sin(2 * np.pi * 40 * (gps - start))

    return SimpleNamespace(
        value=values,
        times=SimpleNamespace(value=gps),
        dt=SimpleNamespace(value=1.0 / sample_rate),
    )


@pytest.mark.parametrize("highpass_hz", [None, 25.0])
def test_load_data_fetches_and_saves_event(
    tmp_path,
    monkeypatch,
    highpass_hz,
):
    calls = {}
    output = tmp_path / "events.h5"

    def fake_get(channels, start, end, *, host, port, pad):
        calls.update(
            channels=channels,
            start=start,
            end=end,
            host=host,
            port=port,
            pad=pad,
        )
        return {
            channels[0]: make_fetched_series(start, end),
        }

    monkeypatch.setattr(tools.TimeSeriesDict, "get", fake_get)

    names = tools.load_data(
        gps_times=[100.0],
        channel="H1:TEST_CHANNEL",
        channel_name="calib",
        output_file=output,
        host="nds.example.test",
        ifo="H1",
        highpass_hz=highpass_hz,
    )

    assert names == ["event_100.000000"]
    assert calls["channels"] == ["H1:TEST_CHANNEL"]
    assert calls["start"] == 92.0
    assert calls["end"] == 108.0
    assert calls["host"] == "nds.example.test"
    assert calls["port"] == 31200

    event = tools.load_event(names[0], output)
    channel_names = set(event["channels"])

    assert "calib" in channel_names
    if highpass_hz is None:
        assert "calib_highpass" not in channel_names
    else:
        assert "calib_highpass" in channel_names

    assert event["ifo"] == "H1"
