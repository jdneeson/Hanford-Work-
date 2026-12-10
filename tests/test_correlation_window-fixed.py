import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT_PATH = Path(__file__).with_name("correlation_window-fixed.py")
SUBMIT_PATH = Path(__file__).with_name("correlation_window-fixed.submit")


def load_search_module():
    spec = importlib.util.spec_from_file_location(
        "correlation_window_fixed",
        SCRIPT_PATH,
    )
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_corr_matches_a_fixed_template_in_trigger_region():
    search = load_search_module()
    rng = np.random.default_rng(42)
    template = rng.normal(size=10)
    event = np.zeros(1600)
    event[875:885] = template

    peak, indices = search.corr(event, template, dt=0.01)

    assert peak == pytest.approx(1.0)
    assert indices["event"]["start"] == 875
    assert indices["event"]["end"] == 885
    assert indices["template"] == {"start": 0, "end": 10}
    assert indices["lag"] == 0


def test_main_uses_shared_preparation_and_preserves_fixed_template_crop(
    tmp_path,
    monkeypatch,
):
    search = load_search_module()
    template_file = tmp_path / "templates.h5"
    data_file = tmp_path / "events.h5"
    output_file = tmp_path / "results.json"
    windows_file = tmp_path / "template_windows.json"
    windows_file.write_text(
        json.dumps({"template": {"start_s": 0.2, "end_s": 0.3}}),
        encoding="utf-8",
    )

    dt = 0.01
    gps = 92.0 + np.arange(1600) * dt
    template = {
        "name": "template",
        "event_gps": 100.0,
        "dt": dt,
        "gps": gps,
        "strain": np.arange(1600, dtype=np.float64),
    }
    event = {
        "name": "event",
        "event_gps": 100.0,
        "dt": dt,
        "gps": gps,
        "strain": np.full(1600, 2.0),
    }
    iterator_calls = []
    correlation_calls = []

    def fake_iter_prepared_events(filename, **kwargs):
        iterator_calls.append((filename, kwargs))
        yield template if filename == template_file else event

    def fake_corr(event_strain, template_strain, dt):
        correlation_calls.append(
            (event_strain.copy(), template_strain.copy(), dt)
        )
        return 0.9, {
            "event": {"start": 875, "end": 885},
            "template": {"start": 0, "end": 10},
            "lag": 0,
        }

    monkeypatch.setattr(search, "selected_names", {"template"})
    monkeypatch.setattr(
        search,
        "iter_prepared_events",
        fake_iter_prepared_events,
    )
    monkeypatch.setattr(search, "corr", fake_corr)

    expected_template_crop = template["strain"][820:830].copy()

    search.main(
        SimpleNamespace(
            templates=template_file,
            data=data_file,
            output=output_file,
            template_windows=windows_file,
        )
    )

    assert iterator_calls == [
        (
            template_file,
            {
                "channel_name": "calib_highpass",
                "whiten": True,
                "event_names": {"template"},
            },
        ),
        (
            data_file,
            {
                "channel_name": "calib_highpass",
                "whiten": True,
            },
        ),
    ]

    event_strain, template_strain, actual_dt = correlation_calls[0]
    np.testing.assert_array_equal(template_strain, expected_template_crop)
    assert actual_dt == pytest.approx(dt)

    assert json.loads(output_file.read_text(encoding="utf-8")) == {
        "templates": ["template"],
        "glitch_names": ["event"],
        "matches": [
            {
                "event_name": "event",
                "template_name": "template",
                "correlation": 0.9,
                "event_window": {"start": 875, "end": 885},
                "template_window": {"start": 0, "end": 10},
                "lag": 0,
            }
        ],
    }


def read_submit_values(path):
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\\[ \t]*\r?\n[ \t]*", " ", text)

    values = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()

    return values


def test_submit_runs_fixed_script_and_transfers_its_dependencies():
    values = read_submit_values(SUBMIT_PATH)
    arguments = values["arguments"]

    assert "python correlation_window-fixed.py" in arguments
    assert "--templates data/correlation_templates.h5" in arguments
    assert "--template-windows template_windows.json" in arguments
    assert "--data data/correlation_shards/events_$(Process).h5" in arguments
    assert "--output correlation_results_$(Process).json" in arguments

    transferred = {
        item.strip()
        for item in values["transfer_input_files"].split(",")
    }
    assert {
        "tools.py",
        "correlation_window-fixed.py",
        "data/correlation_templates.h5",
        "data/correlation_shards/events_$(Process).h5",
        "template_windows.json",
    } <= transferred
    assert "load_data.py" not in transferred
    assert "correlation.py" not in transferred

    assert values["transfer_output_files"] == (
        "correlation_results_$(Process).json"
    )
