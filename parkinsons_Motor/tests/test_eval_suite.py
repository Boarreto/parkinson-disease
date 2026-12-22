"""Tests for the benchmark evaluation report."""

import json
import subprocess

import pytest

from parkinsons_Motor.evaluation import eval_suite


def test_provenance_records_commit_version_and_date() -> None:
    meta = eval_suite.provenance()
    assert set(meta) == {
        "git_commit",
        "git_dirty",
        "package_version",
        "python_version",
        "numpy_version",
        "scipy_version",
        "generated_on",
    }
    assert meta["git_commit"] is None or len(meta["git_commit"]) == 40
    assert len(meta["generated_on"]) == 10  # YYYY-MM-DD
    for key in ("python_version", "numpy_version", "scipy_version"):
        val = meta[key]
        assert isinstance(val, str) and val
        assert "/" not in val and "\\" not in val


def test_provenance_missing_git_executable(monkeypatch) -> None:
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(eval_suite.subprocess, "run", missing_git)
    monkeypatch.setattr(eval_suite, "version", lambda name: "1.0.0")
    meta = eval_suite.provenance()
    assert meta["git_commit"] is None
    assert meta["git_dirty"] is None


def test_provenance_non_repository_directory(monkeypatch) -> None:
    def not_a_repo(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(returncode=128, cmd=cmd)

    monkeypatch.setattr(eval_suite.subprocess, "run", not_a_repo)
    monkeypatch.setattr(eval_suite, "version", lambda name: "1.0.0")
    meta = eval_suite.provenance()
    assert meta["git_commit"] is None
    assert meta["git_dirty"] is None


def test_provenance_missing_package_metadata_records_date(monkeypatch) -> None:
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    def missing_version(name: str) -> str:
        raise eval_suite.PackageNotFoundError(name)

    monkeypatch.setattr(eval_suite.subprocess, "run", missing_git)
    monkeypatch.setattr(eval_suite, "version", missing_version)
    meta = eval_suite.provenance()
    assert meta["package_version"] is None
    assert meta["numpy_version"] is None
    assert meta["scipy_version"] is None
    assert isinstance(meta["generated_on"], str) and len(meta["generated_on"]) == 10


def test_provenance_clean_git_checkout(monkeypatch) -> None:
    commit = "a" * 40

    def fake_run(cmd, *args, **kwargs):
        if cmd == ["git", "status", "--porcelain", "--untracked-files=no"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="")
        if cmd == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=f"{commit}\n")
        raise AssertionError(f"Unexpected command: {cmd!r}")

    monkeypatch.setattr(eval_suite.subprocess, "run", fake_run)
    monkeypatch.setattr(eval_suite, "version", lambda name: "1.0.0")
    meta = eval_suite.provenance()
    assert meta["git_commit"] == commit
    assert meta["git_dirty"] is False


def test_provenance_dirty_git_checkout(monkeypatch) -> None:
    commit = "b" * 40

    def fake_run(cmd, *args, **kwargs):
        if cmd == ["git", "status", "--porcelain", "--untracked-files=no"]:
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=" M parkinsons_Motor/evaluation/eval_suite.py\n"
            )
        if cmd == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=f"{commit}\n")
        raise AssertionError(f"Unexpected command: {cmd!r}")

    monkeypatch.setattr(eval_suite.subprocess, "run", fake_run)
    monkeypatch.setattr(eval_suite, "version", lambda name: "1.0.0")
    meta = eval_suite.provenance()
    assert meta["git_commit"] == commit
    assert meta["git_dirty"] is True


def test_provenance_falls_back_to_none_when_package_metadata_is_missing(monkeypatch) -> None:
    def missing_version(name: str) -> str:
        raise eval_suite.PackageNotFoundError(name)

    monkeypatch.setattr(eval_suite, "version", missing_version)
    meta = eval_suite.provenance()
    assert meta["package_version"] is None
    assert meta["numpy_version"] is None
    assert meta["scipy_version"] is None
    assert isinstance(meta["python_version"], str) and meta["python_version"]


def test_eval_suite_main_exports_runtime_versions_to_json(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(eval_suite, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(eval_suite, "JSON_PATH", tmp_path / "benchmark_eval.json")
    monkeypatch.setattr(eval_suite, "MD_PATH", tmp_path / "benchmark_eval.md")
    monkeypatch.setattr(eval_suite, "evaluate_public", dict)
    monkeypatch.setattr(eval_suite, "evaluate_extended", dict)
    monkeypatch.setattr(eval_suite, "evaluate_heldout", dict)
    monkeypatch.setattr(eval_suite, "TASKS", [])
    monkeypatch.setattr(eval_suite, "EXTENDED_TASKS", [])

    eval_suite.main()

    report = json.loads((tmp_path / "benchmark_eval.json").read_text(encoding="utf-8"))
    prov = report["provenance"]
    for key in ("python_version", "numpy_version", "scipy_version"):
        assert isinstance(prov[key], str) and prov[key]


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
