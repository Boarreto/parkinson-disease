"""Tests for the standalone JSONL trajectory plotter in scripts/plot_trajectory.py."""

import importlib.util
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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


def _tiny_trajectory(n_steps: int = 8) -> DBSTrajectory:
    traj = DBSTrajectory(
        episode_id="unit-test-ep",
        task_id="easy",
        seed=0,
        policy="synthetic_test",
        metadata={"synthetic": True},
    )
    for step in range(n_steps):
        amp = 0.5 + 0.1 * step
        traj.add_step(
            action={
                "motor_command": 0.0,
                "dbs_amplitude": amp + 0.2,
                "dbs_pulse_width": 0.10,
                "dbs_frequency": 130.0,
            },
            observation={
                "beta_arv": max(0.1, 0.8 - 0.05 * step),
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
