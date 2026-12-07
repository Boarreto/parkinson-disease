"""The multi-seed evaluator: summaries, files and the Markdown table."""

import csv
import json

import pytest

from parkinsons_Motor.evaluation.evaluate import (
    evaluate,
    main,
    parse_seeds,
    to_markdown,
    write_report,
)


def test_parse_seeds_accepts_ranges_and_single_values():
    assert parse_seeds(["0-3", "10"]) == [0, 1, 2, 3, 10]


@pytest.fixture(scope="module")
def report():
    return evaluate(["const_mid", "reference"], ["easy", "medium"], [0, 1, 2])


def test_every_episode_is_kept_and_summarised(report):
    assert len(report["episodes"]) == 2 * 2 * 3
    s = report["results"]["const_mid"]["tasks"]["easy"]
    assert s["n"] == 3
    assert s["ci95_low"] <= s["mean"] <= s["ci95_high"]
    assert 0.0 <= s["success_rate"] <= 1.0
    assert s["threshold"] > 0.0


def test_report_records_provenance_and_config(report):
    assert {"git_commit", "generated_on"} <= set(report["provenance"])
    assert report["config"]["seeds"] == [0, 1, 2]


def test_markdown_marks_the_oracle(report):
    md = to_markdown(report)
    assert "| reference (oracle) |" in md
    assert "| const_mid |" in md


def test_files_round_trip(report, tmp_path):
    json_path, csv_path = write_report(report, tmp_path / "run")
    assert json.loads(json_path.read_text(encoding="utf-8"))["config"] == report["config"]
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(report["episodes"])
    assert {r["policy"] for r in rows} == {"const_mid", "reference"}


def test_cli_writes_both_files(tmp_path, capsys):
    main(["--policies", "no_dbs", "--tasks", "easy", "--seeds", "0", "--out", str(tmp_path / "x")])
    assert (tmp_path / "x.json").exists() and (tmp_path / "x.csv").exists()
    assert "| no_dbs |" in capsys.readouterr().out
