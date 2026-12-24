"""The multi-seed evaluator: summaries, files and the Markdown table."""

import csv
import json
import os
from pathlib import Path

import pytest

from parkinsons_Motor.evaluation.evaluate import (
    TASK_GROUPS,
    SeedSpecError,
    evaluate,
    expand_tasks,
    main,
    parse_seeds,
    to_markdown,
    write_report,
)
from parkinsons_Motor.patient_profiles import PROFILE_REGISTRY
from parkinsons_Motor.policies import list_policies
from parkinsons_Motor.tasks.registry import TASK_REGISTRY
from parkinsons_Motor.tests.test_task_registry import LEGACY_ALIASES


def test_parse_seeds_accepts_ranges_and_single_values():
    assert parse_seeds(["0-3", "10"]) == [0, 1, 2, 3, 10]


@pytest.mark.parametrize(
    ("specs", "expected"),
    [
        (["2", "2", "2"], [2]),
        (["0-2", "2", "1-3"], [0, 1, 2, 3]),
        (["5", "1-2", "5"], [5, 1, 2]),
    ],
)
def test_parse_seeds_preserves_first_occurrence(specs, expected):
    assert parse_seeds(specs) == expected


def test_cli_evaluates_each_seed_once(monkeypatch):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    calls = []

    def record_seeds(policies, tasks, seeds, **kwargs):
        calls.append(seeds)
        return {}

    monkeypatch.setattr(evaluate_module, "evaluate", record_seeds)
    monkeypatch.setattr(evaluate_module, "to_markdown", lambda report: "")
    main(["--seeds", "5", "1-2", "5", "2-3"])
    assert calls == [[5, 1, 2, 3]]


def test_cli_lists_profiles_without_running_evaluation(monkeypatch, tmp_path, capsys):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("Listing profiles started an evaluation")

    monkeypatch.setattr(evaluate_module, "evaluate", unexpected_evaluation)
    args = [
        "--list-profiles",
        "--out",
        str(tmp_path / "report"),
        "--trajectories",
        str(tmp_path / "trajectories.jsonl"),
    ]
    assert main(args) is None

    assert capsys.readouterr().out.splitlines() == list(PROFILE_REGISTRY)
    assert not list(tmp_path.iterdir())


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
    assert {
        "git_commit",
        "generated_on",
        "python_version",
        "numpy_version",
        "scipy_version",
    } <= set(report["provenance"])
    assert report["config"]["seeds"] == [0, 1, 2]


def test_write_report_exports_runtime_versions_to_json(tmp_path):
    from parkinsons_Motor.evaluation.eval_suite import provenance

    synthetic_report = {
        "provenance": provenance(),
        "config": {"policies": ["no_dbs"], "tasks": ["easy"], "seeds": [0]},
        "results": {},
        "episodes": [],
    }
    json_path, _ = write_report(synthetic_report, tmp_path / "synthetic")
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    prov = exported["provenance"]
    for key in ("python_version", "numpy_version", "scipy_version"):
        assert isinstance(prov[key], str) and prov[key]


def test_markdown_marks_the_oracle(report):
    md = to_markdown(report)
    assert "| reference (oracle) |" in md
    assert "| const_mid |" in md


def _split_unescaped_pipes(row: str) -> list[str]:
    """Split a Markdown table row on pipes not escaped by an odd run of backslashes."""
    parts: list[str] = []
    start = 0
    i = 0
    while i < len(row):
        if row[i] == "\\":
            i += 2
            continue
        if row[i] == "|":
            parts.append(row[start:i])
            start = i + 1
        i += 1
    parts.append(row[start:])
    return parts


def test_markdown_escapes_policy_names_without_mutating_report():
    policy_names = [
        ("baseline", False, "baseline"),
        ("demo|variant", False, r"demo\|variant"),
        (r"path\policy", False, r"path\\policy"),
        (r"a\|b", False, r"a\\\|b"),
        ("line1\nline2", False, "line1 line2"),
        ("win\r\nrow", False, "win row"),
        ("oracle|priv\nname", True, r"oracle\|priv name (oracle)"),
    ]
    summary = {"mean": 0.5, "ci95_low": 0.25, "ci95_high": 0.75, "success_rate": 0.5}
    raw_names = [name for name, _, _ in policy_names]
    report = {
        "config": {"policies": list(raw_names), "tasks": ["easy", "medium"], "seeds": [0, 1]},
        "results": {
            name: {"privileged": privileged, "tasks": {"easy": summary, "medium": summary}}
            for name, privileged, _ in policy_names
        },
        "episodes": [{"policy": name} for name in raw_names],
    }

    md = to_markdown(report)
    lines = md.splitlines()
    # Header summary line, blank line, table header, separator, one row per policy.
    assert len(lines) == 4 + len(policy_names)
    table_rows = lines[2:]
    column_counts = [len(_split_unescaped_pipes(row)) for row in table_rows]
    # Leading/trailing pipes give len(tasks) + 3 segments (Policy + 2 tasks).
    assert column_counts == [5] * len(table_rows)

    expected_numeric = "0.500 [0.250, 0.750], 50%"
    for row, (_, _, expected_label) in zip(table_rows[2:], policy_names, strict=True):
        cells = [cell.strip() for cell in _split_unescaped_pipes(row)[1:-1]]
        assert cells == [expected_label, expected_numeric, expected_numeric]

    # Raw policy identifiers remain untouched in the report dict (JSON/CSV representation).
    assert report["config"]["policies"] == raw_names
    assert list(report["results"]) == raw_names
    assert [ep["policy"] for ep in report["episodes"]] == raw_names


def test_write_report_uses_utf8(tmp_path, monkeypatch):
    policy = "café, 東京"
    report = {"episodes": [{"policy": policy}]}
    encodings = {}
    original_open = Path.open
    original_write_text = Path.write_text

    # Check the arguments before pathlib can substitute the platform default.
    def record_write_text(path, data, *args, **kwargs):
        encodings[path] = kwargs.get("encoding")
        return original_write_text(path, data, *args, **kwargs)

    def record_open(path, mode="r", *args, **kwargs):
        if "w" in mode and path.suffix == ".csv":
            encodings[path] = kwargs.get("encoding")
        return original_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", record_write_text)
        patch.setattr(Path, "open", record_open)
        json_path, csv_path = write_report(report, tmp_path / "synthetic")

    assert encodings == {json_path: "utf-8", csv_path: "utf-8"}
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    with csv_path.open(encoding="utf-8", newline="") as stream:
        assert [row["policy"] for row in csv.DictReader(stream)] == [policy]


def test_write_report_handles_spaces_and_unicode_in_path(tmp_path):
    synthetic_report = {
        "provenance": {"python_version": "3.x"},
        "config": {"policies": ["no_dbs"], "tasks": ["easy"], "seeds": [0]},
        "results": {},
        "episodes": [
            {
                "policy": "no_dbs",
                "privileged": False,
                "task_id": "easy",
                "seed": 0,
                "patient_profile_id": "default",
                "score": 0.5,
                "success": False,
                "n_steps": 10,
                "total_reward": -1.25,
            }
        ],
    }
    requested = tmp_path / "eval report café_αβ.json"
    expected_json = tmp_path / "eval report café_αβ.json"
    expected_csv = tmp_path / "eval report café_αβ.csv"

    json_path, csv_path = write_report(synthetic_report, requested)

    assert json_path == expected_json
    assert csv_path == expected_csv
    assert json_path.is_file()
    assert csv_path.is_file()
    assert json.loads(json_path.read_text(encoding="utf-8")) == synthetic_report
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected_rows = [{k: str(v) for k, v in ep.items()} for ep in synthetic_report["episodes"]]
    assert rows == expected_rows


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


def test_task_groups_come_from_the_registry_difficulty():
    assert TASK_GROUPS["public"] == ["easy", "medium", "hard"]
    assert len(TASK_GROUPS["expert"]) == 7
    assert all(TASK_REGISTRY[t].difficulty == "expert" for t in TASK_GROUPS["expert"])
    assert TASK_GROUPS["all"] == TASK_GROUPS["public"] + TASK_GROUPS["expert"]
    # Only canonical ids: the legacy aliases appear in no group.
    assert set(TASK_GROUPS["all"]) == {t.task_id for t in TASK_REGISTRY.values()}
    assert "beta_suppression" not in TASK_GROUPS["all"]


def test_expand_tasks_expands_groups_and_keeps_ids():
    assert expand_tasks(["expert"]) == TASK_GROUPS["expert"]
    assert expand_tasks(["public", "fragile_patient"]) == [
        "easy",
        "medium",
        "hard",
        "fragile_patient",
    ]
    assert expand_tasks(["hard", "easy"]) == ["hard", "easy"]
    # An alias becomes the canonical id, so it can't run the same task twice.
    assert expand_tasks(["beta_suppression"]) == ["easy"]
    assert expand_tasks(["easy", "calm_start", "full_episode"]) == ["easy", "hard"]
    # Repeats are dropped, keeping the first occurrence.
    assert expand_tasks(["easy", "public", "all"]) == TASK_GROUPS["all"]


def _cli_config(tmp_path, *tasks):
    main(["--policies", "no_dbs", *tasks, "--seeds", "0", "--out", str(tmp_path / "run")])
    return json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["config"]


def test_cli_evaluates_the_expert_group(tmp_path, capsys):
    config = _cli_config(tmp_path, "--tasks", "expert")
    assert config["tasks"] == TASK_GROUPS["expert"]
    header = capsys.readouterr().out.splitlines()[2]
    assert header == "| Policy | " + " | ".join(TASK_GROUPS["expert"]) + " |"


def test_cli_default_is_still_easy_medium_hard(tmp_path):
    assert _cli_config(tmp_path)["tasks"] == ["easy", "medium", "hard"]


@pytest.mark.parametrize("alias, task_id", sorted(LEGACY_ALIASES.items()))
def test_cli_reports_a_legacy_alias_under_the_canonical_task_id(tmp_path, alias, task_id):
    main(["--policies", "no_dbs", "--tasks", alias, "--seeds", "0", "--out", str(tmp_path / "run")])

    report = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert report["config"]["tasks"] == [task_id]
    assert list(report["results"]["no_dbs"]["tasks"]) == [task_id]
    assert [episode["task_id"] for episode in report["episodes"]] == [task_id]


def test_cli_rejects_an_unknown_task(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--tasks", "no_such_task"])
    assert exc.value.code == 2
    assert "unknown task 'no_such_task'" in capsys.readouterr().err


def test_help_lists_only_canonical_task_ids(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "fragile_patient" in out and "public" in out
    assert "beta_suppression" not in out and "full_episode" not in out


def test_version_prints_the_package_version_without_evaluating(tmp_path, capsys, monkeypatch):
    import parkinsons_Motor
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    def no_evaluation(*args, **kwargs):
        raise AssertionError("--version must not start an evaluation")

    monkeypatch.setattr(evaluate_module, "evaluate", no_evaluation)
    out, trajectories = tmp_path / "report", tmp_path / "steps.jsonl"
    with pytest.raises(SystemExit) as exc:
        main(["--version", "--out", str(out), "--trajectories", str(trajectories)])
    assert exc.value.code == 0
    printed = capsys.readouterr().out.split()
    assert printed[-1] == parkinsons_Motor.__version__
    assert list(tmp_path.iterdir()) == []


def test_version_is_the_same_for_the_module_invocation():
    import subprocess
    import sys

    import parkinsons_Motor

    done = subprocess.run(
        [sys.executable, "-m", "parkinsons_Motor.evaluation.evaluate", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0
    assert done.stdout.split()[-1] == parkinsons_Motor.__version__


class _EvaluationStarted(Exception):
    pass


@pytest.fixture
def no_evaluation(monkeypatch):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    def start(*args, **kwargs):
        raise _EvaluationStarted

    monkeypatch.setattr(evaluate_module, "evaluate", start)


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_cli_rejects_trajectories_that_collide_with_a_report_path(
    tmp_path, monkeypatch, capsys, no_evaluation, suffix
):
    # The report would overwrite the trajectories written before it.
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / f"run{suffix}"
    sentinel.write_text("keep me\n")
    with pytest.raises(SystemExit) as exc:
        main(["--out", "run", "--trajectories", str(sentinel)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--trajectories" in err and f"run{suffix}" in err
    assert sentinel.read_text() == "keep me\n"


def test_cli_compares_normalized_output_paths(tmp_path, monkeypatch, capsys, no_evaluation):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["--out", str(tmp_path / "run.json"), "--trajectories", "sub/../run.csv"])
    assert exc.value.code == 2
    assert "run.csv" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [tmp_path / "sub"]


def test_cli_starts_the_evaluation_when_output_paths_differ(tmp_path, no_evaluation):
    with pytest.raises(_EvaluationStarted):
        main(["--out", str(tmp_path / "run"), "--trajectories", str(tmp_path / "run.jsonl")])


# ── #330: a seed the evaluator cannot read is refused at the CLI boundary ──


@pytest.mark.parametrize("specs", [["abc"], ["4-1"], ["1-"], ["-2"], ["0-3", "x"], ["3.5"]])
def test_parse_seeds_refuses_unusable_specs(specs):
    with pytest.raises(SeedSpecError):
        parse_seeds(specs)


def test_parse_seeds_names_the_offending_value():
    with pytest.raises(SeedSpecError) as caught:
        parse_seeds(["0-2", "abc"])
    assert "'abc'" in str(caught.value)


def test_parse_seeds_keeps_valid_mixed_input_in_order():
    assert parse_seeds(["0-2", "5", "1-3"]) == [0, 1, 2, 5, 3]


@pytest.mark.parametrize("seeds", ["abc", "4-1"])
def test_cli_refuses_a_bad_seed_with_status_2(monkeypatch, capsys, seeds):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    monkeypatch.setattr("sys.argv", ["evaluate", "--seeds", seeds])
    with pytest.raises(SystemExit) as caught:
        evaluate_module.main()
    assert caught.value.code == 2
    assert seeds in capsys.readouterr().err


def _case_insensitive(directory):
    probe = directory / "CaseProbe"
    probe.write_text("")
    try:
        return (directory / "caseprobe").exists()
    finally:
        probe.unlink()


def test_cli_rejects_a_case_alias_of_an_existing_report_file(
    tmp_path, monkeypatch, capsys, no_evaluation
):
    if not _case_insensitive(tmp_path):
        pytest.skip("the temporary directory is on a case-sensitive file system")
    # On macOS and Windows an existing Run.json is also reachable as run.json.
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / "Run.json"
    sentinel.write_text("keep me\n")
    with pytest.raises(SystemExit) as exc:
        main(["--out", "Run", "--trajectories", "run.json"])
    assert exc.value.code == 2
    assert "--trajectories run.json" in capsys.readouterr().err
    assert sentinel.read_text() == "keep me\n"


def test_cli_keeps_files_that_differ_only_in_case_apart_on_a_case_sensitive_file_system(
    tmp_path, monkeypatch, no_evaluation
):
    if _case_insensitive(tmp_path):
        pytest.skip("the temporary directory is on a case-insensitive file system")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Run.json").write_text("report\n")
    (tmp_path / "run.json").write_text("trajectories\n")
    with pytest.raises(_EvaluationStarted):
        main(["--out", "Run", "--trajectories", "run.json"])


def test_cli_rejects_trajectories_that_are_a_hard_link_to_a_report_file(
    tmp_path, capsys, no_evaluation
):
    report = tmp_path / "run.csv"
    report.write_text("keep me\n")
    link = tmp_path / "steps.jsonl"
    try:
        os.link(report, link)
    except OSError as error:
        pytest.skip(f"hard links are not available here: {error}")
    with pytest.raises(SystemExit) as exc:
        main(["--out", str(tmp_path / "run"), "--trajectories", str(link)])
    assert exc.value.code == 2
    assert "run.csv" in capsys.readouterr().err
    assert report.read_text() == "keep me\n"


def test_evaluate_deduplicates_policies_preserving_first_seen_order(monkeypatch):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module
    from parkinsons_Motor.policies import EpisodeResult

    made_policies = []
    run_calls = []

    class StubPolicy:
        def __init__(self, name):
            self.name = name
            self.privileged = False

    def fake_make_policy(name):
        made_policies.append(name)
        return StubPolicy(name)

    def fake_run_episode(policy, task_id, seed, patient_profile_id=None, record=False):
        run_calls.append((policy.name, task_id, seed))
        return EpisodeResult(
            policy=policy.name,
            privileged=policy.privileged,
            task_id=task_id,
            seed=seed,
            patient_profile_id=patient_profile_id or "default",
            score=0.5,
            success=False,
            n_steps=1,
            total_reward=-0.5,
        )

    monkeypatch.setattr(evaluate_module, "make_policy", fake_make_policy)
    monkeypatch.setattr(evaluate_module, "run_episode", fake_run_episode)

    report = evaluate(["const_mid", "no_dbs", "const_mid"], ["easy"], [0, 1])

    assert report["config"]["policies"] == ["const_mid", "no_dbs"]
    assert list(report["results"]) == ["const_mid", "no_dbs"]
    assert [(e["policy"], e["task_id"], e["seed"]) for e in report["episodes"]] == [
        ("const_mid", "easy", 0),
        ("const_mid", "easy", 1),
        ("no_dbs", "easy", 0),
        ("no_dbs", "easy", 1),
    ]
    assert run_calls == [
        ("const_mid", "easy", 0),
        ("const_mid", "easy", 1),
        ("no_dbs", "easy", 0),
        ("no_dbs", "easy", 1),
    ]
    assert made_policies.count("const_mid") == made_policies.count("no_dbs")


def test_cli_evaluates_each_policy_once(monkeypatch, tmp_path, capsys):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module
    from parkinsons_Motor.policies import EpisodeResult

    run_calls = []

    class StubPolicy:
        def __init__(self, name):
            self.name = name
            self.privileged = False

    monkeypatch.setattr(evaluate_module, "make_policy", lambda name: StubPolicy(name))

    def fake_run_episode(policy, task_id, seed, patient_profile_id=None, record=False):
        run_calls.append((policy.name, task_id, seed))
        return EpisodeResult(
            policy=policy.name,
            privileged=policy.privileged,
            task_id=task_id,
            seed=seed,
            patient_profile_id=patient_profile_id or "default",
            score=0.5,
            success=False,
            n_steps=1,
            total_reward=-0.5,
        )

    monkeypatch.setattr(evaluate_module, "run_episode", fake_run_episode)

    main(
        [
            "--policies",
            "no_dbs",
            "const_mid",
            "no_dbs",
            "--tasks",
            "easy",
            "--seeds",
            "0",
            "--out",
            str(tmp_path / "run"),
        ]
    )

    exported = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert exported["config"]["policies"] == ["no_dbs", "const_mid"]
    assert list(exported["results"]) == ["no_dbs", "const_mid"]
    assert [e["policy"] for e in exported["episodes"]] == ["no_dbs", "const_mid"]
    assert run_calls == [("no_dbs", "easy", 0), ("const_mid", "easy", 0)]
    with (tmp_path / "run.csv").open(encoding="utf-8", newline="") as stream:
        assert [row["policy"] for row in csv.DictReader(stream)] == ["no_dbs", "const_mid"]
    out = capsys.readouterr().out
    assert out.index("| no_dbs |") < out.index("| const_mid |")


# ── #579: colliding or overlapping report paths are refused before evaluation ──


@pytest.mark.parametrize("out_arg", ["results", "results.json", "nested/run.v1"])
def test_cli_accepts_ordinary_report_suffixes(tmp_path, monkeypatch, no_evaluation, out_arg):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(_EvaluationStarted):
        main(["--out", out_arg])


@pytest.mark.parametrize("create_file", [False, True])
def test_cli_rejects_normalized_report_path_collision_before_evaluating(
    tmp_path, monkeypatch, capsys, no_evaluation, create_file
):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    monkeypatch.chdir(tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    target = tmp_path / "report.out"
    alias = sub / ".." / "report.out"
    if create_file:
        target.write_text("keep me\n")

    monkeypatch.setattr(evaluate_module, "report_paths", lambda out: (target, alias))
    with pytest.raises(SystemExit) as exc:
        main(["--out", "report"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "colliding report paths" in err
    assert "report.out" in err
    if create_file:
        assert target.read_text() == "keep me\n"


@pytest.mark.parametrize("create_file", [False, True])
def test_cli_rejects_case_alias_report_path_collision_before_evaluating(
    tmp_path, monkeypatch, capsys, no_evaluation, create_file
):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    monkeypatch.chdir(tmp_path)
    first = tmp_path / "Report.out"
    second = tmp_path / "report.out"
    if create_file:
        first.write_text("keep me\n")

    # Ensure case-insensitive normalization is tested deterministically on every OS.
    monkeypatch.setattr(os.path, "normcase", lambda p: os.fspath(p).lower())
    monkeypatch.setattr(evaluate_module, "report_paths", lambda out: (first, second))
    with pytest.raises(SystemExit) as exc:
        main(["--out", "Report"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "colliding report paths" in err
    assert "Report.out" in err and "report.out" in err
    if create_file:
        assert first.read_text() == "keep me\n"


def test_cli_rejects_hard_linked_report_paths_before_evaluating(tmp_path, capsys, no_evaluation):
    json_path = tmp_path / "run.json"
    csv_path = tmp_path / "run.csv"
    json_path.write_text("keep me\n")
    try:
        os.link(json_path, csv_path)
    except OSError as error:
        pytest.skip(f"hard links are not available here: {error}")

    with pytest.raises(SystemExit) as exc:
        main(["--out", str(tmp_path / "run")])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "colliding report paths" in err
    assert "run.json" in err and "run.csv" in err
    assert json_path.read_text() == "keep me\n"


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_cli_rejects_report_path_that_is_an_existing_directory(
    tmp_path, capsys, no_evaluation, suffix
):
    existing_dir = tmp_path / f"run{suffix}"
    existing_dir.mkdir()

    with pytest.raises(SystemExit) as exc:
        main(["--out", str(tmp_path / "run")])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"run{suffix}" in err
    assert "existing directory" in err
    assert existing_dir.is_dir()


# ── #585: registry-based task group expansion, deduplication and error handling ──


@pytest.mark.parametrize("group", ["public", "expert", "all"])
def test_expand_tasks_groups_follow_canonical_registry_order(group):
    canonical = [key for key, task in TASK_REGISTRY.items() if key == task.task_id]
    expected = {
        "public": [t for t in canonical if TASK_REGISTRY[t].difficulty != "expert"],
        "expert": [t for t in canonical if TASK_REGISTRY[t].difficulty == "expert"],
        "all": canonical,
    }[group]

    assert expand_tasks([group]) == expected
    assert expand_tasks([group]) == TASK_GROUPS[group]


def test_expand_tasks_deduplicates_groups_and_explicit_ids_in_first_seen_order():
    first_pub, last_pub = TASK_GROUPS["public"][0], TASK_GROUPS["public"][-1]
    first_exp = TASK_GROUPS["expert"][0]

    assert expand_tasks([last_pub, "public", first_pub, first_exp, first_exp]) == [
        last_pub,
        *(t for t in TASK_GROUPS["public"] if t != last_pub),
        first_exp,
    ]
    assert expand_tasks([first_exp, "public", "expert", last_pub]) == [
        first_exp,
        *TASK_GROUPS["public"],
        *(t for t in TASK_GROUPS["expert"] if t != first_exp),
    ]
    assert expand_tasks(["expert", "all", first_exp]) == [
        *TASK_GROUPS["expert"],
        *TASK_GROUPS["public"],
    ]


def test_cli_passes_deduplicated_tasks_in_first_seen_order(monkeypatch):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    calls = []

    def record_tasks(policies, tasks, seeds, **kwargs):
        calls.append(tasks)
        return {}

    first_pub, last_pub = TASK_GROUPS["public"][0], TASK_GROUPS["public"][-1]
    first_exp = TASK_GROUPS["expert"][0]
    monkeypatch.setattr(evaluate_module, "evaluate", record_tasks)
    monkeypatch.setattr(evaluate_module, "to_markdown", lambda report: "")

    main(["--tasks", last_pub, "public", first_exp, first_pub, first_exp])

    assert calls == [
        [
            last_pub,
            *(t for t in TASK_GROUPS["public"] if t != last_pub),
            first_exp,
        ]
    ]


@pytest.mark.parametrize(
    "task_args",
    [
        ["unknown_task_id"],
        ["public", "unknown_task_id"],
    ],
)
def test_cli_rejects_unknown_task_without_starting_evaluation(capsys, no_evaluation, task_args):
    with pytest.raises(SystemExit) as exc:
        main(["--tasks", *task_args])

    assert exc.value.code == 2
    assert "unknown task 'unknown_task_id'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "policy_args",
    [
        ["heurstic"],
        ["heuristic", "heurstic"],
    ],
)
def test_cli_names_the_unknown_policy_and_the_available_ones(capsys, no_evaluation, policy_args):
    with pytest.raises(SystemExit) as exc:
        main(["--policies", *policy_args])

    assert exc.value.code == 2
    # The last line is the message; the lines above it are argparse's usage block.
    message = capsys.readouterr().err.splitlines()[-1]
    assert "argument --policies: invalid choice: 'heurstic'" in message
    for name in list_policies():
        assert name in message


_SMALL_RUN = ["--policies", "no_dbs", "--tasks", "easy", "--seeds", "0"]


@pytest.mark.parametrize(
    "method, target",
    [
        ("mkdir", "reports"),
        ("write_text", "run.json"),
        ("open", "run.csv"),
    ],
)
def test_cli_reports_a_failed_report_write_without_a_table(
    tmp_path, monkeypatch, capsys, method, target
):
    original = getattr(Path, method)

    def refuse(self, *args, **kwargs):
        if self.name == target:
            raise PermissionError(13, "Permission denied", str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, method, refuse)

    with pytest.raises(SystemExit) as exc:
        main([*_SMALL_RUN, "--out", str(tmp_path / "reports" / "run")])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: cannot write report" in captured.err
    assert target in captured.err and "Permission denied" in captured.err
    assert "Traceback" not in captured.err


def test_cli_reports_an_output_folder_that_is_a_file(tmp_path, capsys):
    (tmp_path / "taken").write_text("not a folder", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main([*_SMALL_RUN, "--out", str(tmp_path / "taken" / "run")])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cannot write report" in captured.err and "taken" in captured.err


def test_write_report_still_raises_for_python_callers(tmp_path):
    (tmp_path / "taken").write_text("not a folder", encoding="utf-8")
    report = evaluate(["no_dbs"], ["easy"], [0])

    with pytest.raises(OSError):
        write_report(report, tmp_path / "taken" / "run")
