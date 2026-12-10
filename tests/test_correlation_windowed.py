import json
import re
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

import correlation_windowed as search


def make_prepared_event(name, values, dt=0.01):
    values = np.asarray(values, dtype=np.float64)
    return {
        "name": name,
        "event_gps": 100.0,
        "strain": values,
        "gps": 92.0 + np.arange(values.size) * dt,
        "dt": dt,
        "source_channel": "calib_highpass",
        "whitened": True,
    }


def make_signal_event(name):
    """Make an event with a signal in the 8–10 second search region."""
    values = np.zeros(1600, dtype=np.float64)
    rng = np.random.default_rng(42)
    values[800:1000] = rng.normal(size=200)
    return make_prepared_event(name, values)


def test_parse_args_accepts_template_archive_and_data_shard(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "correlation_windowed.py",
            "--template-data", "data/full_events.h5",
            "--data", "data/events_0.h5",
            "--output", "results_0.json",
            "--threshold", "0.75",
        ],
    )

    args = search.parse_args()

    assert args.template_data == Path("data/full_events.h5")
    assert args.data == Path("data/events_0.h5")
    assert args.output == Path("results_0.json")
    assert args.threshold == pytest.approx(0.75)


def test_sliding_window_returns_expected_window_count_and_step():
    data = np.arange(200, dtype=np.float64)

    windows, segment_size, step = search.sliding_window(
        data,
        segment_length=0.5,
        overlap_length=0.48,
        sample_rate=100,
    )

    assert segment_size == 50
    assert step == 2
    assert windows.shape == (76, 50)
    np.testing.assert_array_equal(windows[0], data[:50])
    np.testing.assert_array_equal(windows[1], data[2:52])


def test_sliding_window_rejects_invalid_overlap_and_short_data():
    with pytest.raises(ValueError, match="overlap"):
        search.sliding_window(
            np.arange(100),
            segment_length=0.5,
            overlap_length=0.5,
            sample_rate=100,
        )

    with pytest.raises(ValueError, match="Need at least"):
        search.sliding_window(
            np.arange(20),
            segment_length=0.5,
            overlap_length=0.48,
            sample_rate=100,
        )


def test_corr_identical_event_has_unit_peak_and_valid_indices():
    rng = np.random.default_rng(7)
    values = rng.normal(size=1600)

    peak, indices = search.corr(values, values, dt=0.01)

    assert peak == pytest.approx(1.0)
    assert 800 <= indices["event_window"]["start"] < 1000
    assert indices["event_window"]["end"] <= 1000
    assert 800 <= indices["template_window"]["start"] < 1000
    assert indices["template_window"]["end"] <= 1000
    assert 0 <= indices["lag"] < 50


def test_corr_zero_signal_returns_zero():
    peak, _ = search.corr(
        np.zeros(1600),
        np.zeros(1600),
        dt=0.01,
    )

    assert peak == 0.0


def test_prepare_for_search_uses_shared_tools_preparation(monkeypatch):
    event = {"name": "sample"}
    expected = {"name": "sample", "strain": np.ones(1600), "dt": 0.01}
    calls = {}

    def fake_prepare_event(received_event, **kwargs):
        calls["event"] = received_event
        calls["kwargs"] = kwargs
        return expected

    monkeypatch.setattr(search, "prepare_event", fake_prepare_event)

    result = search.prepare_for_search(event)

    assert result is expected
    assert calls["event"] is event
    assert calls["kwargs"] == {
        "channel_name": "calib_highpass",
        "whiten": True,
    }


def test_main_reuses_template_and_excludes_its_self_match(
    tmp_path,
    monkeypatch,
):
    template_file = tmp_path / "full_template_events.h5"
    data_shard = tmp_path / "events_0.h5"
    output_file = tmp_path / "results" / "results_0.json"

    template = make_signal_event("template")
    matching = make_signal_event("matching")
    nonmatching = make_prepared_event(
        "nonmatching",
        np.zeros(1600),
    )

    selected_names = {"template"}
    preparation_calls = []

    def fake_iter_prepared_events(filename, **kwargs):
        # Templates must come from the full archive.
        assert filename == template_file
        assert kwargs["channel_name"] == "calib_highpass"
        assert kwargs["whiten"] is True
        assert kwargs["event_names"] == selected_names
        yield template

    def fake_iter_events(filename):
        assert filename == data_shard
        yield {"name": "template"}
        yield {"name": "matching"}
        yield {"name": "nonmatching"}

    prepared_by_name = {
        "matching": matching,
        "nonmatching": nonmatching,
    }

    def fake_prepare_for_search(event):
        preparation_calls.append(event["name"])
        return prepared_by_name[event["name"]]

    monkeypatch.setattr(search, "selected_names", selected_names)
    monkeypatch.setattr(
        search,
        "iter_prepared_events",
        fake_iter_prepared_events,
    )
    monkeypatch.setattr(search, "iter_events", fake_iter_events)
    monkeypatch.setattr(
        search,
        "prepare_for_search",
        fake_prepare_for_search,
    )

    args = SimpleNamespace(
        template_data=template_file,
        data=data_shard,
        output=output_file,
        threshold=0.8,
    )
    search.main(args)

    results = json.loads(output_file.read_text(encoding="utf-8"))

    assert results == {
        "templates": ["template"],
        "glitch_names": ["matching"],
    }
    # The template was reused; only non-template events were prepared here.
    assert preparation_calls == ["matching", "nonmatching"]


def test_main_fails_when_selected_template_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(search, "selected_names", {"missing"})
    monkeypatch.setattr(
        search,
        "iter_prepared_events",
        lambda *args, **kwargs: iter(()),
    )

    args = SimpleNamespace(
        template_data=tmp_path / "templates.h5",
        data=tmp_path / "events.h5",
        output=tmp_path / "results.json",
        threshold=0.8,
    )

    with pytest.raises(ValueError, match="Selected templates not found"):
        search.main(args)


def read_submit_values(submit_file):
    """Parse basic Condor fields after joining continued lines."""
    text = submit_file.read_text(encoding="utf-8")
    text = re.sub(r"\\[ \t]*\r?\n[ \t]*", " ", text)

    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()

    return values, text


def test_submit_arguments_match_script_cli():
    submit_file = Path(__file__).with_name("correlation_windowed.submit")
    values, _ = read_submit_values(submit_file)
    arguments = values["arguments"]

    assert "python correlation_windowed.py" in arguments
    assert "--template-data data/O4b_glitches_test.h5" in arguments
    assert "--data data/correlation_shards/events_$(Process).h5" in arguments
    assert (
        "--output correlation_windowed_results_$(Process).json"
        in arguments
    )
    assert "--threshold 0.8" in arguments
    assert "--template-windows" not in arguments


def test_submit_transfers_required_files_and_expected_output():
    submit_file = Path(__file__).with_name("correlation_windowed.submit")
    values, text = read_submit_values(submit_file)

    input_files = {
        item.strip()
        for item in values["transfer_input_files"].split(",")
    }
    output_files = {
        item.strip()
        for item in values["transfer_output_files"].split(",")
    }

    assert "tools.py" in input_files
    assert "correlation_windowed.py" in input_files
    assert "data/O4b_glitches_test.h5" in input_files
    assert (
        "data/correlation_shards/events_$(Process).h5"
        in input_files
    )

    assert "correlation_templates.h5" not in input_files
    assert "template_windows.json" not in input_files

    assert output_files == {
        "correlation_windowed_results_$(Process).json"
    }
    assert re.search(r"^queue\s+100\s*$", text, re.MULTILINE)
