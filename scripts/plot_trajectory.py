"""Plot beta, tremor, and applied DBS amplitude from a saved JSONL trajectory.

Loads one episode with :class:`parkinsons_Motor.training.trajectory.DBSTrajectoryDataset`
and plots ``beta_arv``, ``tremor_arv``, and ``dbs_amplitude_ma`` against ``step_index``.

When run without ``--trajectory`` or ``--output``, generates a tiny synthetic/demo
JSONL episode inside a temporary directory, loads it back, and writes the PNG
figure only to that temporary directory so the repository stays clean.

Usage (from ``parkinsons_Motor/``):
  uv run --extra analysis python ../scripts/plot_trajectory.py
  uv run --extra analysis python ../scripts/plot_trajectory.py --trajectory path/to/eval.jsonl --output /tmp/traj.png
  uv run --extra analysis python ../scripts/plot_trajectory.py --trajectory path/to/eval.jsonl --task hard --output /tmp/traj.png
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from parkinsons_Motor.training.trajectory import DBSTrajectory


def _require_matplotlib():
    """Lazily import matplotlib with the Agg backend for offline plotting."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting requires the optional 'analysis' dependencies (matplotlib). "
            'Install them with `uv sync --extra analysis` or `pip install -e "parkinsons_Motor[analysis]"`.'
        ) from exc
    return plt


def build_synthetic_trajectory(n_steps: int = 24) -> DBSTrajectory:
    """Create a small synthetic/demo DBS trajectory for offline plotting."""
    from parkinsons_Motor.training.trajectory import DBSTrajectory

    traj = DBSTrajectory(
        episode_id="synthetic-demo-0",
        task_id="demo",
        seed=0,
        policy="synthetic_demo",
        metadata={"synthetic": True},
    )
    for step in range(n_steps):
        phase = step / max(1, n_steps - 1)
        amp = round(0.6 + 1.4 * (0.5 - 0.5 * math.cos(math.pi * phase)), 3)
        beta = round(max(0.05, 0.85 - 0.55 * phase + 0.04 * math.sin(2 * math.pi * phase)), 4)
        tremor = round(max(0.05, 0.50 - 0.30 * phase + 0.05 * math.cos(3 * math.pi * phase)), 4)
        traj.add_step(
            action={
                "motor_command": 0.1,
                "dbs_amplitude": amp,
                "dbs_pulse_width": 0.10,
                "dbs_frequency": 130.0,
            },
            observation={
                "beta_arv": beta,
                "tremor_arv": tremor,
                "dbs_amplitude_ma": amp,
            },
            reward=0.5,
            done=(step == n_steps - 1),
        )
    return traj


def load_trajectory(
    jsonl_path: Path,
    index: int | None = None,
    task: str | None = None,
    episode_id: str | None = None,
) -> DBSTrajectory:
    """Load one trajectory by 0-based index from a JSONL file.

    ``task`` and ``episode_id`` filter the episodes before ``index`` selects
    one. When an ``episode_id`` repeats, ``index`` is required so the choice
    is explicit; a unique ID needs no index.
    """
    from parkinsons_Motor.training.trajectory import DBSTrajectoryDataset

    dataset = DBSTrajectoryDataset.load_jsonl(jsonl_path)
    if len(dataset) == 0:
        raise ValueError(f"No trajectories found in {jsonl_path}")
    selected = list(dataset)
    if task is not None:
        selected = [traj for traj in selected if traj.task_id == task]
        if not selected:
            available = ", ".join(sorted({traj.task_id for traj in dataset}))
            raise ValueError(
                f"No trajectories with task {task!r} in {jsonl_path} (available: {available})"
            )
    if episode_id is not None:
        matches = [traj for traj in selected if traj.episode_id == episode_id]
        if not matches:
            available = ", ".join(sorted({traj.episode_id for traj in dataset}))
            raise ValueError(
                f"No trajectories with episode_id {episode_id!r} in {jsonl_path} "
                f"(available: {available})"
            )
        if len(matches) > 1 and index is None:
            raise ValueError(
                f"episode_id {episode_id!r} appears {len(matches)} times in {jsonl_path}; "
                "pass --index to choose one"
            )
        selected = matches
    if index is None:
        index = 0
    if not (0 <= index < len(selected)):
        scope = ""
        if task is not None:
            scope += f" matching task {task!r}"
        if episode_id is not None:
            scope += f" matching episode_id {episode_id!r}"
        raise IndexError(
            f"Trajectory index {index} out of range for {jsonl_path} "
            f"(contains {len(selected)}{scope})"
        )
    traj = selected[index]
    if len(traj.steps) == 0:
        raise ValueError(f"Trajectory {traj.episode_id!r} in {jsonl_path} has 0 steps")
    return traj


def format_summary(traj: DBSTrajectory, source: str) -> str:
    """Text-only summary of one trajectory. Imports nothing optional."""
    seed = "unknown" if traj.seed is None else str(traj.seed)
    return "\n".join(
        [
            f"Trajectory summary ({source})",
            f"  Episode: {traj.episode_id}",
            f"  Task:    {traj.task_id}",
            f"  Seed:    {seed}",
            f"  Steps:   {traj.n_steps}",
        ]
    )


def create_trajectory_figure(traj: DBSTrajectory, *, synthetic: bool = False) -> Figure:
    """Build a two-panel matplotlib figure of biomarkers and applied DBS amplitude."""
    plt = _require_matplotlib()
    steps = [s.step_index for s in traj.steps]
    betas = traj.beta_arvs()
    tremors = traj.tremor_arvs()
    applied_amps = [
        float(s.observation.get("dbs_amplitude_ma", s.action.get("dbs_amplitude", 0.0)))
        for s in traj.steps
    ]
    is_synthetic = synthetic or bool(traj.metadata.get("synthetic", False))

    fig, (ax_bio, ax_dbs) = plt.subplots(2, 1, figsize=(8.5, 5.5), sharex=True)

    ax_bio.plot(steps, betas, color="#1f77b4", linewidth=2.0, label="Beta ARV (13–30 Hz)")
    ax_bio.plot(steps, tremors, color="#ff7f0e", linewidth=2.0, label="Tremor ARV (3–8 Hz)")
    ax_bio.set_ylabel("Biomarker level (norm. [0, 1])")
    ax_bio.set_ylim(-0.05, 1.05)
    ax_bio.grid(True, alpha=0.3)
    ax_bio.legend(loc="upper right")

    ax_dbs.step(
        steps,
        applied_amps,
        where="post",
        color="#2ca02c",
        linewidth=2.0,
        label="Applied DBS amplitude (dbs_amplitude_ma)",
    )
    ax_dbs.set_ylabel("Applied DBS amplitude (mA)")
    ax_dbs.set_xlabel("Step index (20 ms/step)")
    ax_dbs.grid(True, alpha=0.3)
    ax_dbs.legend(loc="upper right")

    if is_synthetic:
        fig.suptitle(
            f"SYNTHETIC / DEMO TRAJECTORY — {traj.episode_id} (not benchmark data)",
            fontsize=12,
            fontweight="bold",
        )
        ax_bio.text(
            0.02,
            0.06,
            "SYNTHETIC DEMO DATA",
            transform=ax_bio.transAxes,
            fontsize=9,
            color="#b22222",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff5f5", "edgecolor": "#b22222"},
        )
    else:
        fig.suptitle(
            f"DBS Trajectory: {traj.episode_id} (task={traj.task_id}, policy={traj.policy})",
            fontsize=12,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_trajectory(traj: DBSTrajectory, output_path: Path, *, synthetic: bool = False) -> Path:
    """Render and save a trajectory figure to ``output_path``."""
    plt = _require_matplotlib()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = create_trajectory_figure(traj, synthetic=synthetic)
    try:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot beta, tremor, and applied DBS amplitude from a saved JSONL trajectory."
    )
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=None,
        help="Path to a saved JSONL trajectory file. Uses a synthetic demo episode if omitted.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="0-based episode index to plot from the JSONL file (default: 0).",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Only consider episodes with this task id before applying --index.",
    )
    parser.add_argument(
        "--episode-id",
        default=None,
        help="Select an episode by its episode_id; pass --index if the ID repeats.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Uses a temporary directory if omitted.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help=(
            "Print a text summary of the selected trajectory instead of writing a PNG. "
            "Needs no plotting dependencies."
        ),
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="motorassist_trajectory_") as tmpdir:
        tmp_path = Path(tmpdir)
        is_synthetic = args.trajectory is None
        if args.trajectory is None:
            from parkinsons_Motor.training.trajectory import DBSTrajectoryDataset

            jsonl_path = tmp_path / "synthetic_demo_trajectory.jsonl"
            DBSTrajectoryDataset([build_synthetic_trajectory()]).save_jsonl(jsonl_path)
        else:
            jsonl_path = args.trajectory

        try:
            traj = load_trajectory(
                jsonl_path, index=args.index, task=args.task, episode_id=args.episode_id
            )
        except (FileNotFoundError, IndexError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.summary:
            source = (
                str(args.trajectory) if args.trajectory is not None else "synthetic demo episode"
            )
            print(format_summary(traj, source))
            return 0
        out_path = args.output if args.output is not None else tmp_path / "trajectory_plot.png"
        try:
            saved = plot_trajectory(traj, out_path, synthetic=is_synthetic)
        except ImportError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(
            f"Plotted trajectory {traj.episode_id!r} ({traj.n_steps} steps, "
            f"synthetic={is_synthetic}) -> {saved} ({saved.stat().st_size} bytes)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
