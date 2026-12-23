"""Tests for the standalone JSONL trajectory plotter in scripts/plot_trajectory.py."""

import builtins
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from parkinsons_Motor.training.trajectory import DBSTrajectory, DBSTrajectoryDataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_trajectory.py"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("plot_trajectory", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_trajectory(
    n_steps: int = 8,
    *,
    episode_id: str = "unit-test-ep",
    seed: int = 0,
    beta_base: float = 0.8,
    amp_base: float = 0.5,
    task_id: str = "easy",
) -> DBSTrajectory:
    traj = DBSTrajectory(
        episode_id=episode_id,
        task_id=task_id,
        seed=seed,
        policy="synthetic_test",
        metadata={"synthetic": True},
    )
    for step in range(n_steps):
        amp = amp_base + 0.1 * step
        traj.add_step(
            action={
                "motor_command": 0.0,
                "dbs_amplitude": amp + 0.2,
                "dbs_pulse_width": 0.10,
                "dbs_frequency": 130.0,
            },
            observation={
                "beta_arv": max(0.1, beta_base - 0.05 * step),
                "tremor_arv": max(0.1, 0.5 - 0.03 * step),
                "dbs_amplitude_ma": amp,
            },
            reward=0.4,
            done=(step == n_steps - 1),
        )
    return traj


def test_plot_trajectory_writes_png_to_tmp_path(tmp_path: Path) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "episode.jsonl"
    out_png = tmp_path / "nested" / "trajectory.png"
    DBSTrajectoryDataset([_tiny_trajectory()]).save_jsonl(jsonl_path)

    rc = mod.main(["--trajectory", str(jsonl_path), "--output", str(out_png)])

    assert rc == 0
    assert out_png.is_file()
    data = out_png.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > len(PNG_SIGNATURE)


def test_plot_trajectory_standalone_synthetic_demo_exits_cleanly() -> None:
    mod = _load_script_module()
    rc = mod.main([])
    assert rc == 0


def test_create_trajectory_figure_populates_labels_legends_and_lines() -> None:
    mod = _load_script_module()
    traj = _tiny_trajectory(n_steps=6)

    fig = mod.create_trajectory_figure(traj, synthetic=True)
    try:
        assert len(fig.axes) == 2
        ax_bio, ax_dbs = fig.axes

        assert "SYNTHETIC" in fig._suptitle.get_text()
        assert "norm." in ax_bio.get_ylabel()
        assert "mA" in ax_dbs.get_ylabel()
        assert "Step index" in ax_dbs.get_xlabel()

        bio_legend = ax_bio.get_legend()
        dbs_legend = ax_dbs.get_legend()
        assert bio_legend is not None
        assert dbs_legend is not None
        bio_labels = [t.get_text() for t in bio_legend.get_texts()]
        dbs_labels = [t.get_text() for t in dbs_legend.get_texts()]
        assert any("Beta" in label for label in bio_labels)
        assert any("Tremor" in label for label in bio_labels)
        assert any("DBS amplitude" in label for label in dbs_labels)

        assert len(ax_bio.get_lines()) == 2
        assert len(ax_dbs.get_lines()) == 1
        assert len(ax_bio.get_lines()[0].get_ydata()) == 6
        assert len(ax_dbs.get_lines()[0].get_ydata()) == 6
    finally:
        plt.close(fig)


def test_plot_trajectory_closes_figure_on_savefig_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module()
    traj = _tiny_trajectory(n_steps=6)
    out_png = tmp_path / "fail.png"
    err = OSError("controlled savefig failure")
    seen_figures: list[Figure] = []

    def _fail_savefig(self: Figure, *args, **kwargs) -> None:
        seen_figures.append(self)
        raise err

    monkeypatch.setattr(Figure, "savefig", _fail_savefig)

    unrelated_fig = plt.figure()
    try:
        before_fignums = set(plt.get_fignums())
        assert unrelated_fig.number in before_fignums

        with pytest.raises(OSError) as exc_info:
            mod.plot_trajectory(traj, out_png, synthetic=True)

        assert exc_info.value is err
        assert len(seen_figures) == 1
        assert seen_figures[0] is not unrelated_fig
        assert seen_figures[0].number not in plt.get_fignums()
        assert set(plt.get_fignums()) == before_fignums
        assert plt.fignum_exists(unrelated_fig.number)
    finally:
        plt.close(unrelated_fig)


def test_plot_trajectory_closes_own_figure_on_success(tmp_path: Path) -> None:
    mod = _load_script_module()
    traj = _tiny_trajectory(n_steps=6)
    out_png = tmp_path / "ok.png"

    unrelated_fig = plt.figure()
    try:
        before_fignums = set(plt.get_fignums())
        assert unrelated_fig.number in before_fignums

        saved = mod.plot_trajectory(traj, out_png, synthetic=True)

        assert saved == out_png
        assert out_png.is_file()
        assert set(plt.get_fignums()) == before_fignums
        assert plt.fignum_exists(unrelated_fig.number)
    finally:
        plt.close(unrelated_fig)


def test_main_missing_input_file_returns_nonzero_without_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    missing_path = tmp_path / "does_not_exist.jsonl"
    out_png = tmp_path / "out.png"

    rc = mod.main(["--trajectory", str(missing_path), "--output", str(out_png)])

    captured = capsys.readouterr()
    assert rc != 0
    assert "Error:" in captured.err
    assert "Traceback" not in captured.err
    assert not out_png.exists()


def test_main_empty_dataset_returns_nonzero_without_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "empty.jsonl"
    jsonl_path.write_text("", encoding="utf-8")
    out_png = tmp_path / "out.png"

    rc = mod.main(["--trajectory", str(jsonl_path), "--output", str(out_png)])

    captured = capsys.readouterr()
    assert rc != 0
    assert "Error:" in captured.err
    assert "No trajectories found" in captured.err
    assert "Traceback" not in captured.err
    assert not out_png.exists()


def test_main_zero_step_episode_returns_nonzero_without_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "zero_steps.jsonl"
    out_png = tmp_path / "out.png"
    DBSTrajectoryDataset([_tiny_trajectory(n_steps=0)]).save_jsonl(jsonl_path)

    rc = mod.main(["--trajectory", str(jsonl_path), "--output", str(out_png)])

    captured = capsys.readouterr()
    assert rc != 0
    assert "Error:" in captured.err
    assert "0 steps" in captured.err
    assert "Traceback" not in captured.err
    assert not out_png.exists()


@pytest.mark.parametrize("bad_index", [-1, 1])
def test_main_out_of_range_index_returns_nonzero_without_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_index: int
) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "single.jsonl"
    out_png = tmp_path / "out.png"
    DBSTrajectoryDataset([_tiny_trajectory(n_steps=4)]).save_jsonl(jsonl_path)

    rc = mod.main(
        ["--trajectory", str(jsonl_path), "--index", str(bad_index), "--output", str(out_png)]
    )

    captured = capsys.readouterr()
    assert rc != 0
    assert "Error:" in captured.err
    assert "out of range" in captured.err
    assert "Traceback" not in captured.err
    assert not out_png.exists()


def test_main_does_not_swallow_unexpected_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "episode.jsonl"
    out_png = tmp_path / "out.png"
    DBSTrajectoryDataset([_tiny_trajectory(n_steps=4)]).save_jsonl(jsonl_path)

    def _boom(*args, **kwargs):
        raise RuntimeError("unexpected boom")

    monkeypatch.setattr(mod, "load_trajectory", _boom)

    with pytest.raises(RuntimeError, match="unexpected boom"):
        mod.main(["--trajectory", str(jsonl_path), "--output", str(out_png)])

    assert not out_png.exists()


def test_summary_mode_prints_episode_facts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "summary.jsonl"
    out_png = tmp_path / "never_written.png"
    DBSTrajectoryDataset([_tiny_trajectory(n_steps=5, episode_id="summary-ep", seed=7)]).save_jsonl(
        jsonl_path
    )

    rc = mod.main(["--trajectory", str(jsonl_path), "--summary", "--output", str(out_png)])

    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert "summary-ep" in captured.out
    assert "easy" in captured.out
    assert "Seed:    7" in captured.out
    assert "Steps:   5" in captured.out
    assert str(jsonl_path) in captured.out
    assert not out_png.exists()


def test_summary_mode_works_without_matplotlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "summary.jsonl"
    DBSTrajectoryDataset([_tiny_trajectory(n_steps=3, episode_id="no-mpl-ep")]).save_jsonl(
        jsonl_path
    )
    real_import = builtins.__import__

    def _block_matplotlib(name: str, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ModuleNotFoundError("No module named 'matplotlib'", name="matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_matplotlib)

    rc = mod.main(["--trajectory", str(jsonl_path), "--summary"])

    captured = capsys.readouterr()
    assert rc == 0
    assert "no-mpl-ep" in captured.out
    assert "analysis" not in captured.err


def test_summary_mode_covers_the_synthetic_demo(capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_script_module()

    rc = mod.main(["--summary"])

    captured = capsys.readouterr()
    assert rc == 0
    assert "synthetic demo episode" in captured.out
    assert "synthetic-demo-0" in captured.out


def test_format_summary_reports_an_unknown_seed() -> None:
    mod = _load_script_module()
    traj = _tiny_trajectory(n_steps=2, episode_id="seeded-by-none")
    traj.seed = None

    text = mod.format_summary(traj, "episode.jsonl")

    assert "Episode: seeded-by-none" in text
    assert "Seed:    unknown" in text
    assert "Steps:   2" in text


def test_help_succeeds_without_site_packages() -> None:
    proc = subprocess.run(
        [sys.executable, "-S", str(SCRIPT_PATH), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "--trajectory" in proc.stdout
    assert "--index" in proc.stdout
    assert "--output" in proc.stdout


def test_missing_matplotlib_raises_actionable_error_for_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module()
    traj = _tiny_trajectory(n_steps=4)
    real_import = builtins.__import__

    def _block_matplotlib(name: str, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ModuleNotFoundError("No module named 'matplotlib'", name="matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_matplotlib)

    with pytest.raises(ImportError, match="analysis"):
        mod.create_trajectory_figure(traj, synthetic=True)

    with pytest.raises(ImportError, match="analysis"):
        mod.plot_trajectory(traj, tmp_path / "missing.png", synthetic=True)


def test_missing_matplotlib_cli_reports_actionable_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    real_import = builtins.__import__

    def _block_matplotlib(name: str, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ModuleNotFoundError("No module named 'matplotlib'", name="matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_matplotlib)

    rc = mod.main([])
    captured = capsys.readouterr()

    assert rc == 1
    assert "analysis" in captured.err
    assert "uv sync --extra analysis" in captured.err


def test_load_trajectory_selects_first_and_last_episode(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="ep-first", seed=1, beta_base=0.9, amp_base=0.4),
        _tiny_trajectory(n_steps=3, episode_id="ep-middle", seed=2, beta_base=0.7, amp_base=0.8),
        _tiny_trajectory(n_steps=4, episode_id="ep-last", seed=3, beta_base=0.6, amp_base=1.2),
    ]
    jsonl_path = tmp_path / "multi.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)

    first = mod.load_trajectory(jsonl_path, 0)
    assert first.episode_id == "ep-first"
    assert first.seed == 1
    assert first.n_steps == 2
    assert first.beta_arvs() == pytest.approx(episodes[0].beta_arvs())

    last_index = len(episodes) - 1
    last = mod.load_trajectory(jsonl_path, last_index)
    assert last.episode_id == "ep-last"
    assert last.seed == 3
    assert last.n_steps == 4
    assert last.beta_arvs() == pytest.approx(episodes[last_index].beta_arvs())


@pytest.mark.parametrize("index", [-1, 2])
def test_load_trajectory_rejects_negative_and_out_of_range_index(
    tmp_path: Path, index: int
) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="ep-0"),
        _tiny_trajectory(n_steps=2, episode_id="ep-1"),
    ]
    jsonl_path = tmp_path / "two.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)

    with pytest.raises(IndexError, match=rf"Trajectory index {index} out of range.*contains 2"):
        mod.load_trajectory(jsonl_path, index)


def test_load_trajectory_rejects_empty_dataset(tmp_path: Path) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "empty.jsonl"
    DBSTrajectoryDataset([]).save_jsonl(jsonl_path)

    with pytest.raises(ValueError, match="No trajectories found"):
        mod.load_trajectory(jsonl_path, 0)


def test_load_trajectory_rejects_selected_zero_step_episode(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="non-empty-ep"),
        _tiny_trajectory(n_steps=0, episode_id="zero-step-ep"),
    ]
    jsonl_path = tmp_path / "with_zero_step.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)

    assert mod.load_trajectory(jsonl_path, 0).episode_id == "non-empty-ep"
    with pytest.raises(ValueError, match=r"zero-step-ep.*0 steps"):
        mod.load_trajectory(jsonl_path, 1)


def test_load_trajectory_filters_by_task(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="ep-easy", task_id="easy"),
        _tiny_trajectory(n_steps=2, episode_id="ep-hard-0", task_id="hard"),
        _tiny_trajectory(n_steps=2, episode_id="ep-hard-1", task_id="hard"),
    ]
    jsonl_path = tmp_path / "mixed_tasks.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)

    assert mod.load_trajectory(jsonl_path, 0, task="hard").episode_id == "ep-hard-0"
    assert mod.load_trajectory(jsonl_path, 1, task="hard").episode_id == "ep-hard-1"
    with pytest.raises(IndexError, match=r"contains 2 matching task 'hard'"):
        mod.load_trajectory(jsonl_path, 2, task="hard")


def test_load_trajectory_rejects_an_absent_task(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="ep-easy", task_id="easy"),
        _tiny_trajectory(n_steps=2, episode_id="ep-hard", task_id="hard"),
    ]
    jsonl_path = tmp_path / "mixed_tasks.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)

    with pytest.raises(
        ValueError, match=r"No trajectories with task 'absent'.*available: easy, hard"
    ):
        mod.load_trajectory(jsonl_path, 0, task="absent")


def test_plot_trajectory_cli_selects_a_task(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="ep-easy", task_id="easy"),
        _tiny_trajectory(n_steps=2, episode_id="ep-hard", task_id="hard"),
    ]
    jsonl_path = tmp_path / "mixed_tasks.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)
    out_png = tmp_path / "hard.png"

    rc = mod.main(["--trajectory", str(jsonl_path), "--task", "hard", "--output", str(out_png)])

    assert rc == 0
    assert out_png.is_file()


def test_plot_trajectory_cli_reports_an_absent_task(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "episode.jsonl"
    DBSTrajectoryDataset([_tiny_trajectory(task_id="easy")]).save_jsonl(jsonl_path)

    rc = mod.main(["--trajectory", str(jsonl_path), "--task", "absent"])

    assert rc == 1
    assert "No trajectories with task 'absent'" in capsys.readouterr().err


def test_create_trajectory_figure_prefers_applied_over_requested_amplitude() -> None:
    mod = _load_script_module()
    requested = [2.0, 2.5, 3.0]
    applied = [0.25, 0.75, 1.5]
    traj = DBSTrajectory(
        episode_id="applied-pref-ep",
        task_id="easy",
        seed=0,
        policy="synthetic_test",
        metadata={"synthetic": True},
    )
    for step, (req_amp, app_amp) in enumerate(zip(requested, applied)):
        traj.add_step(
            action={
                "motor_command": 0.0,
                "dbs_amplitude": req_amp,
                "dbs_pulse_width": 0.10,
                "dbs_frequency": 130.0,
            },
            observation={
                "beta_arv": 0.5,
                "tremor_arv": 0.3,
                "dbs_amplitude_ma": app_amp,
            },
            reward=0.1,
            done=(step == len(applied) - 1),
        )

    fig = mod.create_trajectory_figure(traj, synthetic=True)
    try:
        _, ax_dbs = fig.axes
        dbs_line = ax_dbs.get_lines()[0]
        assert list(dbs_line.get_ydata()) == applied
        assert list(dbs_line.get_xdata()) == [0, 1, 2]
    finally:
        plt.close(fig)


def test_create_trajectory_figure_falls_back_to_action_amplitude() -> None:
    mod = _load_script_module()
    requested = [1.25, 2.5, 0.75]
    traj = DBSTrajectory(
        episode_id="action-fallback-ep",
        task_id="easy",
        seed=0,
        policy="synthetic_test",
        metadata={"synthetic": True},
    )
    for step, req_amp in enumerate(requested):
        traj.add_step(
            action={
                "motor_command": 0.0,
                "dbs_amplitude": req_amp,
                "dbs_pulse_width": 0.10,
                "dbs_frequency": 130.0,
            },
            observation={
                "beta_arv": 0.5,
                "tremor_arv": 0.3,
            },
            reward=0.1,
            done=(step == len(requested) - 1),
        )

    fig = mod.create_trajectory_figure(traj, synthetic=True)
    try:
        _, ax_dbs = fig.axes
        dbs_line = ax_dbs.get_lines()[0]
        assert list(dbs_line.get_ydata()) == requested
        assert list(dbs_line.get_xdata()) == [0, 1, 2]
    finally:
        plt.close(fig)


def test_create_trajectory_figure_falls_back_to_zero_amplitude() -> None:
    mod = _load_script_module()
    traj = DBSTrajectory(
        episode_id="zero-fallback-ep",
        task_id="easy",
        seed=0,
        policy="synthetic_test",
        metadata={"synthetic": True},
    )
    for step in range(3):
        traj.add_step(
            action={
                "motor_command": 0.0,
                "dbs_pulse_width": 0.10,
                "dbs_frequency": 130.0,
            },
            observation={
                "beta_arv": 0.5,
                "tremor_arv": 0.3,
            },
            reward=0.1,
            done=(step == 2),
        )

    fig = mod.create_trajectory_figure(traj, synthetic=True)
    try:
        _, ax_dbs = fig.axes
        dbs_line = ax_dbs.get_lines()[0]
        assert list(dbs_line.get_ydata()) == [0.0, 0.0, 0.0]
        assert list(dbs_line.get_xdata()) == [0, 1, 2]
    finally:
        plt.close(fig)


def test_create_trajectory_figure_aligns_beta_tremor_and_step_indices() -> None:
    mod = _load_script_module()
    expected_steps = [0, 1, 2]
    expected_betas = [0.75, 0.5, 0.25]
    expected_tremors = [0.625, 0.375, 0.125]
    expected_applied = [0.5, 1.0, 1.5]
    traj = DBSTrajectory(
        episode_id="alignment-ep",
        task_id="easy",
        seed=0,
        policy="synthetic_test",
        metadata={"synthetic": True},
    )
    for step, (beta, tremor, amp) in enumerate(
        zip(expected_betas, expected_tremors, expected_applied)
    ):
        traj.add_step(
            action={
                "motor_command": 0.0,
                "dbs_amplitude": amp + 0.5,
                "dbs_pulse_width": 0.10,
                "dbs_frequency": 130.0,
            },
            observation={
                "beta_arv": beta,
                "tremor_arv": tremor,
                "dbs_amplitude_ma": amp,
            },
            reward=0.1,
            done=(step == len(expected_steps) - 1),
        )

    fig = mod.create_trajectory_figure(traj, synthetic=True)
    try:
        ax_bio, ax_dbs = fig.axes
        beta_line, tremor_line = ax_bio.get_lines()
        dbs_line = ax_dbs.get_lines()[0]

        assert list(beta_line.get_xdata()) == expected_steps
        assert list(beta_line.get_ydata()) == expected_betas
        assert list(tremor_line.get_xdata()) == expected_steps
        assert list(tremor_line.get_ydata()) == expected_tremors
        assert list(dbs_line.get_xdata()) == expected_steps
        assert list(dbs_line.get_ydata()) == expected_applied
    finally:
        plt.close(fig)


def test_load_trajectory_selects_a_unique_episode_id(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="ep-a", seed=1),
        _tiny_trajectory(n_steps=2, episode_id="ep-b", seed=2),
    ]
    jsonl_path = tmp_path / "episodes.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)

    assert mod.load_trajectory(jsonl_path, episode_id="ep-b").seed == 2


def test_load_trajectory_rejects_an_absent_episode_id(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="ep-a"),
        _tiny_trajectory(n_steps=2, episode_id="ep-b"),
    ]
    jsonl_path = tmp_path / "episodes.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)

    with pytest.raises(
        ValueError, match=r"No trajectories with episode_id 'absent'.*available: ep-a, ep-b"
    ):
        mod.load_trajectory(jsonl_path, episode_id="absent")


def test_load_trajectory_requires_an_index_for_duplicate_episode_ids(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="dup", seed=1),
        _tiny_trajectory(n_steps=2, episode_id="dup", seed=2),
    ]
    jsonl_path = tmp_path / "duplicate_ids.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)

    with pytest.raises(ValueError, match=r"episode_id 'dup' appears 2 times.*pass --index"):
        mod.load_trajectory(jsonl_path, episode_id="dup")
    assert mod.load_trajectory(jsonl_path, index=1, episode_id="dup").seed == 2


def test_plot_trajectory_cli_selects_an_episode_id(tmp_path: Path) -> None:
    mod = _load_script_module()
    episodes = [
        _tiny_trajectory(n_steps=2, episode_id="ep-a"),
        _tiny_trajectory(n_steps=2, episode_id="ep-b"),
    ]
    jsonl_path = tmp_path / "episodes.jsonl"
    DBSTrajectoryDataset(episodes).save_jsonl(jsonl_path)
    out_png = tmp_path / "ep-b.png"

    rc = mod.main(
        ["--trajectory", str(jsonl_path), "--episode-id", "ep-b", "--output", str(out_png)]
    )

    assert rc == 0
    assert out_png.is_file()


def test_plot_trajectory_cli_reports_an_absent_episode_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    jsonl_path = tmp_path / "episode.jsonl"
    DBSTrajectoryDataset([_tiny_trajectory(episode_id="ep-a")]).save_jsonl(jsonl_path)

    rc = mod.main(["--trajectory", str(jsonl_path), "--episode-id", "absent"])

    assert rc == 1
    assert "No trajectories with episode_id 'absent'" in capsys.readouterr().err
