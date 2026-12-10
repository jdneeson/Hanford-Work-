import re
from pathlib import Path

import pytest

import load_hveto


def test_load_hveto_reads_sorted_unique_times(tmp_path):
    csv_file = tmp_path / "triggers.csv"
    csv_file.write_text(
        "gps_time,frequency,snr\n"
        "100.25,40,12\n"
        "99.5,50,15\n"
        "100.25,60,20\n"
        "\n",
        encoding="utf-8",
    )

    assert load_hveto.load_hveto(csv_file) == [99.5, 100.25]


def test_select_batch_partitions_triggers_evenly():
    triggers = list(range(10))
    batches = [
        load_hveto.select_batch(triggers, job_index, num_jobs=3)
        for job_index in range(3)
    ]

    assert batches == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8, 9],
    ]
    assert [trigger for batch in batches for trigger in batch] == triggers


def test_select_batch_allows_empty_batches():
    triggers = [10, 20]
    batches = [
        load_hveto.select_batch(triggers, job_index, num_jobs=4)
        for job_index in range(4)
    ]

    assert [trigger for batch in batches for trigger in batch] == triggers


@pytest.mark.parametrize(
    ("job_index", "num_jobs"),
    [(-1, 3), (3, 3), (0, 0)],
)
def test_parse_args_rejects_invalid_batch(job_index, num_jobs, monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "load_hveto.py",
            "--input", "triggers.csv",
            "--output", "output.h5",
            "--job-index", str(job_index),
            "--num-jobs", str(num_jobs),
            "--ifo", "H1",
            "--host", "nds.example.test",
        ],
    )

    with pytest.raises(SystemExit):
        load_hveto.parse_args()


def test_main_passes_selected_batch_to_tools_loader(
    tmp_path,
    monkeypatch,
):
    csv_file = tmp_path / "triggers.csv"
    csv_file.write_text(
        "gps_time,frequency,snr\n"
        "100.5,40,12\n"
        "101.5,50,15\n"
        "102.5,60,20\n"
        "103.5,70,25\n",
        encoding="utf-8",
    )
    output_file = tmp_path / "shards" / "glitches_1.h5"
    calls = {}

    def fake_load_data(**kwargs):
        calls.update(kwargs)

    monkeypatch.setattr(load_hveto, "load_data", fake_load_data)
    monkeypatch.setattr(
        "sys.argv",
        [
            "load_hveto.py",
            "--input", str(csv_file),
            "--output", str(output_file),
            "--job-index", "1",
            "--num-jobs", "2",
            "--ifo", "H1",
            "--host", "nds.example.test",
            "--port", "31200",
        ],
    )

    load_hveto.main()

    assert calls["gps_times"] == [102.5, 103.5]
    assert calls["channel"] == "H1:SUS-ETMX_L3_MASTER_OUT_UL_DQ"
    assert calls["channel_name"] == "calib"
    assert calls["output_file"] == output_file
    assert calls["host"] == "nds.example.test"
    assert calls["port"] == 31200
    assert calls["ifo"] == "H1"
    assert calls["window_size"] == 16.0
    assert calls["highpass_hz"] == 25.0
    assert output_file.parent.is_dir()


def read_submit_values(submit_file):
    text = submit_file.read_text(encoding="utf-8")
    text = re.sub(r"\\[ \t]*\r?\n[ \t]*", " ", text)

    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def test_submit_file_transfers_script_and_inputs():
    submit_file = Path(__file__).with_name("load_hveto.submit")
    values = read_submit_values(submit_file)

    transferred = {
        item.strip()
        for item in values["transfer_input_files"].split(",")
    }

    assert "load_hveto.py" in transferred
    assert "tools.py" in transferred
    assert "omicron_triggers_O4c_1month.csv" in transferred
    assert "--input omicron_triggers_O4c_1month.csv" in values["arguments"]


def test_submit_file_job_indices_and_outputs_are_consistent():
    submit_file = Path(__file__).with_name("load_hveto.submit")
    values = read_submit_values(submit_file)
    arguments = values["arguments"]
    output_pattern = "data/shards/glitches_$(Process).h5"

    assert re.search(r"^queue\s+100\s*$", submit_file.read_text(), re.MULTILINE)
    assert "--job-index $(Process)" in arguments
    assert "--num-jobs 100" in arguments
    assert f"--output {output_pattern}" in arguments
    assert values["transfer_output_files"] == output_pattern
