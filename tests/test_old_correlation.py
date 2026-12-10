import re
from types import SimpleNamespace
from pathlib import Path
import json 

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

import old_correlation


def make_prepared_event(name, window_values):
    """Create a synthetic 16-second event with a known 8–10s window."""
    strain = np.zeros(64, dtype=np.float64)
    strain[32:40] = np.asarray(window_values, dtype=np.float64)

    return {
        "name": name,
        "event_gps": 100.0,
        "strain": strain,
        "gps": 92.0 + np.arange(strain.size) * 0.25,
        "dt": 0.25,
        "source_channel": "calib_highpass",
        "whitened": True,
    }


def test_corr_same_signal_has_unit_peak():
    values = np.zeros(64, dtype=np.float64)
    values[32:40] = [1, 1, 1, 1, -1, -1, -1, -1]

    result = old_correlation.corr(values, values, dt=0.25)

    assert np.max(np.abs(result)) == pytest.approx(1.0)


def test_corr_returns_zero_for_zero_norm_input():
    result = old_correlation.corr(
        np.zeros(64),
        np.zeros(64),
        dt=0.25,
    )

    np.testing.assert_array_equal(result, np.zeros(8))


def test_corr_rejects_mismatched_search_window_shapes():
    with pytest.raises(ValueError, match="matching shapes"):
        old_correlation.corr(
            np.zeros(39),
            np.zeros(40),
            dt=0.25,
        )


def test_corr_rejects_invalid_sample_interval():
    with pytest.raises(ValueError, match="dt"):
        old_correlation.corr(
            np.zeros(64),
            np.zeros(64),
            dt=0,
        )


def test_prepare_for_search_uses_tools_preparation(monkeypatch):
    event = {"name": "sample"}
    expected = {"name": "sample", "strain": np.ones(64), "dt": 0.25}
    calls = {}

    def fake_prepare_event(received_event, **kwargs):
        calls["event"] = received_event
        calls["kwargs"] = kwargs
        return expected

    monkeypatch.setattr(old_correlation, "prepare_event", fake_prepare_event)

    result = old_correlation.prepare_for_search(event)

    assert result is expected
    assert calls["event"] is event
    assert calls["kwargs"] == {
        "channel_name": "calib_highpass",
        "whiten": True,
    }


def test_main_loads_templates_from_template_archive_and_searches_data_shard(
    tmp_path,
    monkeypatch,
):
    template_archive = tmp_path / "full_template_events.h5"
    data_shard = tmp_path / "events_0.h5"
    output_json = tmp_path / "results" / "correlation_results_0.json"
    output_plot = tmp_path / "plots" / "confusion_matrix_0.png"

    template = make_prepared_event(
        "template",
        [1, 1, 1, 1, -1, -1, -1, -1],
    )
    matching = make_prepared_event(
        "matching",
        [1, 1, 1, 1, -1, -1, -1, -1],
    )
    nonmatching = make_prepared_event(
        "nonmatching",
        [1, -1, 1, -1, 1, -1, 1, -1],
    )

    selected_names = {"template"}
    preparation_calls = []

    def fake_iter_prepared_events(filename, **kwargs):
        # Templates must come from the full archive, not the search shard.
        assert filename == template_archive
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

    monkeypatch.setattr(old_correlation, "selected_names", selected_names)
    monkeypatch.setattr(
        old_correlation,
        "iter_prepared_events",
        fake_iter_prepared_events,
    )
    monkeypatch.setattr(old_correlation, "iter_events", fake_iter_events)
    monkeypatch.setattr(
        old_correlation,
        "prepare_for_search",
        fake_prepare_for_search,
    )

    args = SimpleNamespace(
        template_data=template_archive,
        data=data_shard,
        output=output_json,
        plot=output_plot,
        threshold=0.8,
    )
    old_correlation.main(args)

    results = json.loads(output_json.read_text(encoding="utf-8"))

    assert results == {
        "template_data_file": str(template_archive),
        "data_file": str(data_shard),
        "threshold": 0.8,
        "templates": ["template"],
        "all_event_names": ["matching", "nonmatching", "template"],
        "glitch_names": ["matching"],
    }

    # The template was prepared from the template archive and reused,
    # rather than prepared a second time from the search shard.
    assert preparation_calls == ["matching", "nonmatching"]
    assert output_plot.is_file()


def test_main_fails_if_a_selected_template_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(old_correlation, "selected_names", {"missing"})
    monkeypatch.setattr(
        old_correlation,
        "iter_prepared_events",
        lambda *args, **kwargs: iter(()),
    )

    args = SimpleNamespace(
        template_data=tmp_path / "templates.h5",
        data=tmp_path / "events.h5",
        output=tmp_path / "results.json",
        plot=tmp_path / "plot.png",
        threshold=0.8,
    )

    with pytest.raises(ValueError, match="Selected templates not found"):
        old_correlation.main(args)


def read_submit_values(submit_file):
    """Read basic Condor key/value fields, joining backslash continuations."""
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


def test_submit_arguments_match_old_correlation_cli():
    submit_file = Path(__file__).with_name("old_correlation.submit")
    values, _ = read_submit_values(submit_file)
    arguments = values["arguments"]

    assert "python old_correlation.py" in arguments
    assert "--template-data data/O4b_glitches_test.h5" in arguments
    assert "--data data/correlation_shards/events_$(Process).h5" in arguments
    assert "--output correlation_results_$(Process).json" in arguments
    assert "--plot confusion_matrix_$(Process).png" in arguments
    assert "--threshold 0.8" in arguments


def test_submit_transfers_required_files_and_outputs():
    submit_file = Path(__file__).with_name("old_correlation.submit")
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
    assert "old_correlation.py" in input_files
    assert "data/O4b_glitches_test.h5" in input_files
    assert (
        "data/correlation_shards/events_$(Process).h5"
        in input_files
    )

    assert "correlation_results_$(Process).json" in output_files
    assert "confusion_matrix_$(Process).png" in output_files
    assert re.search(r"^queue\s+100\s*$", text, re.MULTILINE)
