"""Tests for the benchmark evaluation report."""

import json

import pytest

from parkinsons_Motor.evaluation import eval_suite


def test_provenance_records_commit_version_and_date() -> None:
    meta = eval_suite.provenance()
    assert set(meta) == {"git_commit", "git_dirty", "package_version", "generated_on"}
    assert meta["git_commit"] is None or len(meta["git_commit"]) == 40
    assert len(meta["generated_on"]) == 10  # YYYY-MM-DD


def test_markdown_report_states_its_provenance() -> None:
    meta = {
        "git_commit": "a" * 40,
        "git_dirty": False,
        "package_version": "0.1.0",
        "generated_on": "2026-12-03",
    }
    public = {task: {} for task in eval_suite.TASKS}
    extended = {task: {} for task in eval_suite.EXTENDED_TASKS}
    heldout = {task: {} for task in eval_suite.TASKS + eval_suite.EXTENDED_TASKS}
    report = eval_suite.build_markdown(public, extended, heldout, meta)
    assert f"from commit `{'a' * 40}`" in report
    assert "package version 0.1.0" in report


def test_summary_reports_sample_std_and_t_confidence_interval() -> None:
    summary = eval_suite.summarize_scores([0.2, 0.4, 0.6, 0.8])
    assert summary["n"] == 4
    assert summary["mean"] == pytest.approx(0.5)
    assert summary["sample_std"] == pytest.approx(0.2581989, rel=1e-6)
    # t(0.975, df=3) = 3.1824463; half-width = 3.1824463 * 0.2581989 / 2 = 0.4108521
    assert summary["ci95_low"] == pytest.approx(0.5 - 0.4108521, rel=1e-6)
    assert summary["ci95_high"] == pytest.approx(0.5 + 0.4108521, rel=1e-6)
    assert summary["std"] == pytest.approx(0.2236068, rel=1e-6)  # population std, unchanged


def test_summary_handles_single_and_empty_runs() -> None:
    single = eval_suite.summarize_scores([0.7])
    assert single["ci95_low"] == single["ci95_high"] == pytest.approx(0.7)
    assert eval_suite.summarize_scores([])["n"] == 0


def test_full_suite_writes_a_complete_report(tmp_path, monkeypatch) -> None:
    """Run the whole benchmark (about 4 s) into a temporary directory."""
    monkeypatch.setattr(eval_suite, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(eval_suite, "JSON_PATH", tmp_path / "benchmark_eval.json")
    monkeypatch.setattr(eval_suite, "MD_PATH", tmp_path / "benchmark_eval.md")

    eval_suite.main()

    report = json.loads((tmp_path / "benchmark_eval.json").read_text(encoding="utf-8"))
    assert set(report) >= {"public", "extended", "heldout", "public_seeds", "provenance"}
    for split, tasks in (("public", eval_suite.TASKS), ("extended", eval_suite.EXTENDED_TASKS)):
        assert set(report[split]) == set(tasks)
        for task_id in tasks:
            assert set(report[split][task_id]) == set(eval_suite.POLICIES)
            for block in report[split][task_id].values():
                summary = block["summary"]
                assert summary["n"] == len(eval_suite.PUBLIC_SEEDS)
                assert summary["ci95_low"] <= summary["mean"] <= summary["ci95_high"]
                assert 0.0 <= summary["min"] <= summary["max"] <= 1.0
                assert 0 <= block["successes"] <= block["num_runs"]
    assert set(report["heldout"]) == set(eval_suite.HELDOUT_CONFIG)
    markdown = (tmp_path / "benchmark_eval.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Benchmark Evaluation Report")
    assert "95% CI" in markdown
