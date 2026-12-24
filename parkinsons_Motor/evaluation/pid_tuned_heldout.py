"""Evaluate ``pid_tuned`` on patient profiles held out from ``pid_search``.

Pre-registered split (defined before running the evaluation):

* Search split (from ``evaluation/pid_search.py`` / ``outputs/search/pid_search.json``):
  task ``hard``, profile ``refractory``, seeds ``1000-1031`` (n=32).
* Held-out evaluation split:
  task ``hard``, held-out profiles ``balanced``, ``fragile``, ``responsive``
  (plus in-search reference profile ``refractory`` for transfer comparison),
  held-out seeds ``2000-2009`` (n=10 per profile/policy).

Leaderboard seeds ``0-9`` are excluded from both search and evaluation.

    uv run --no-sync python -m parkinsons_Motor.evaluation.pid_tuned_heldout
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
from collections.abc import Sequence
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from parkinsons_Motor.evaluation.eval_suite import summarize_scores
from parkinsons_Motor.evaluation.evaluate import CSV_FIELDS, SeedSpecError, parse_seeds
from parkinsons_Motor.evaluation.pid_search import EVALUATION_SEEDS as LEADERBOARD_SEEDS
from parkinsons_Motor.evaluation.pid_search import JSON_PATH as PID_SEARCH_JSON
from parkinsons_Motor.patient_profiles import PROFILE_REGISTRY
from parkinsons_Motor.policies import EpisodeResult, make_policy, run_episode
from parkinsons_Motor.policies.pid import TUNED_SETTINGS
from parkinsons_Motor.tasks.registry import TASK_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "outputs" / "eval" / "pid_tuned_heldout_profiles"

# Fixed search split from evaluation/pid_search.py and outputs/search/pid_search.json.
SEARCH_TASK_ID = "hard"
SEARCH_PROFILES: tuple[str, ...] = ("refractory",)
SEARCH_SEEDS: tuple[int, ...] = tuple(range(1000, 1032))

# Fixed held-out evaluation split (disjoint from search profiles, search seeds, and leaderboard).
HELDOUT_PROFILES: tuple[str, ...] = ("balanced", "fragile", "responsive")
ALL_EVAL_PROFILES: tuple[str, ...] = (*HELDOUT_PROFILES, *SEARCH_PROFILES)
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(2000, 2010))

DEFAULT_POLICIES: tuple[str, ...] = (
    "no_dbs",
    "const_mid",
    "safety_aware",
    "heuristic",
    "pid",
    "pid_tuned",
    "reference",
)

REPRODUCTION_COMMAND = (
    "uv run --no-sync python -m parkinsons_Motor.evaluation.pid_tuned_heldout "
    "--out ../outputs/eval/pid_tuned_heldout_profiles"
)


def validate_split(
    *,
    search_profiles: Sequence[str] = SEARCH_PROFILES,
    heldout_profiles: Sequence[str] = HELDOUT_PROFILES,
    search_seeds: Sequence[int] = SEARCH_SEEDS,
    eval_seeds: Sequence[int] = HELDOUT_SEEDS,
    leaderboard_seeds: Sequence[int] = tuple(LEADERBOARD_SEEDS),
) -> None:
    """Ensure held-out profiles and seeds are valid and disjoint from search/leaderboard."""
    for profile_id in (*search_profiles, *heldout_profiles):
        if profile_id not in PROFILE_REGISTRY:
            raise ValueError(
                f"Unknown patient profile {profile_id!r}. Available: {list(PROFILE_REGISTRY)}"
            )
    profile_overlap = set(search_profiles) & set(heldout_profiles)
    if profile_overlap:
        raise ValueError(
            f"held-out profiles must not overlap search profiles: {sorted(profile_overlap)}"
        )
    search_seed_overlap = set(search_seeds) & set(eval_seeds)
    if search_seed_overlap:
        raise ValueError(
            f"evaluation seeds must not overlap search seeds: {sorted(search_seed_overlap)[:10]}"
        )
    leaderboard_overlap = set(leaderboard_seeds) & set(eval_seeds)
    if leaderboard_overlap:
        raise ValueError(
            "evaluation seeds must not overlap leaderboard seeds 0-9: "
            f"{sorted(leaderboard_overlap)}"
        )


def _runtime_provenance() -> dict[str, Any]:
    def package_version_of(dist_name: str) -> str | None:
        try:
            return version(dist_name)
        except PackageNotFoundError:
            return None

    return {
        "package_version": package_version_of("openenv-parkinsons_Motor"),
        "python_version": platform.python_version() or None,
        "numpy_version": package_version_of("numpy"),
        "scipy_version": package_version_of("scipy"),
        "generated_on": date.today().isoformat(),
        "pid_search_source": PID_SEARCH_JSON.relative_to(REPO_ROOT).as_posix(),
        "reproduction_command": REPRODUCTION_COMMAND,
    }


def _load_search_metadata() -> dict[str, Any]:
    if not PID_SEARCH_JSON.exists():
        return {
            "task_id": SEARCH_TASK_ID,
            "profiles": list(SEARCH_PROFILES),
            "seeds": list(SEARCH_SEEDS),
            "num_seeds": len(SEARCH_SEEDS),
            "settings_match_committed": None,
        }
    saved = json.loads(PID_SEARCH_JSON.read_text(encoding="utf-8"))
    return {
        "task_id": saved.get("task_id", SEARCH_TASK_ID),
        "profiles": list(TASK_REGISTRY[saved.get("task_id", SEARCH_TASK_ID)].patient_profile_ids),
        "seeds": list(saved.get("seeds", SEARCH_SEEDS)),
        "num_seeds": len(saved.get("seeds", SEARCH_SEEDS)),
        "population": saved.get("population"),
        "iterations": saved.get("iterations"),
        "training_mean": saved.get("training_mean"),
        "settings_match_committed": saved.get("settings") == TUNED_SETTINGS,
    }


def evaluate_heldout_profiles(
    *,
    task_id: str = SEARCH_TASK_ID,
    policies: Sequence[str] = DEFAULT_POLICIES,
    heldout_profiles: Sequence[str] = HELDOUT_PROFILES,
    in_search_profiles: Sequence[str] = SEARCH_PROFILES,
    seeds: Sequence[int] = HELDOUT_SEEDS,
) -> dict[str, Any]:
    """Run deterministic offline evaluation across held-out and in-search profiles."""
    if task_id not in TASK_REGISTRY:
        raise ValueError(f"Unknown task {task_id!r}. Available: {list(TASK_REGISTRY)}")
    validate_split(
        search_profiles=in_search_profiles,
        heldout_profiles=heldout_profiles,
        search_seeds=SEARCH_SEEDS,
        eval_seeds=seeds,
    )
    unique_policies = list(dict.fromkeys(policies))
    eval_profiles = list(dict.fromkeys([*heldout_profiles, *in_search_profiles]))
    threshold = TASK_REGISTRY[task_id].success_threshold

    episodes: list[EpisodeResult] = []
    results: dict[str, dict[str, Any]] = {}
    for policy_name in unique_policies:
        privileged = make_policy(policy_name).privileged
        results[policy_name] = {"privileged": privileged, "profiles": {}}
        for profile_id in eval_profiles:
            runs = [
                run_episode(
                    make_policy(policy_name),
                    task_id,
                    seed,
                    patient_profile_id=profile_id,
                )
                for seed in seeds
            ]
            episodes.extend(runs)
            summary: dict[str, Any] = summarize_scores(r.score for r in runs)
            summary["successes"] = sum(int(r.success) for r in runs)
            summary["success_rate"] = summary["successes"] / len(runs) if runs else 0.0
            summary["threshold"] = threshold
            summary["split"] = "held-out" if profile_id in heldout_profiles else "in-search"
            results[policy_name]["profiles"][profile_id] = summary

    comparisons: dict[str, dict[str, float]] = {}
    if "pid_tuned" in results:
        for profile_id in eval_profiles:
            tuned_mean = results["pid_tuned"]["profiles"][profile_id]["mean"]
            row: dict[str, float] = {}
            for ref in ("pid", "safety_aware", "heuristic", "const_mid", "no_dbs"):
                if ref in results:
                    row[f"vs_{ref}"] = tuned_mean - results[ref]["profiles"][profile_id]["mean"]
            comparisons[profile_id] = row

    return {
        "provenance": _runtime_provenance(),
        "split": {
            "search": _load_search_metadata(),
            "evaluation": {
                "task_id": task_id,
                "heldout_profiles": list(heldout_profiles),
                "in_search_profiles": list(in_search_profiles),
                "seeds": list(seeds),
                "num_seeds": len(seeds),
                "excluded_leaderboard_seeds": list(LEADERBOARD_SEEDS),
            },
        },
        "config": {
            "policies": unique_policies,
            "task_id": task_id,
            "profiles": eval_profiles,
            "seeds": list(seeds),
            "threshold": threshold,
        },
        "results": results,
        "comparisons": comparisons,
        "episodes": [e.to_dict() for e in episodes],
    }


def _fmt_summary(summary: dict[str, Any]) -> str:
    return (
        f"{summary['mean']:.3f} [{summary['ci95_low']:.3f}, {summary['ci95_high']:.3f}] "
        f"(n={summary['n']}, min={summary['min']:.3f}, max={summary['max']:.3f})"
    )


def to_markdown(report: dict[str, Any]) -> str:
    """Render a standalone Markdown report matching repo baseline conventions."""
    search = report["split"]["search"]
    ev = report["split"]["evaluation"]
    profiles = report["config"]["profiles"]
    threshold = report["config"]["threshold"]
    prov = report["provenance"]

    lines = [
        "# `pid_tuned` Held-Out Patient Profile Evaluation Report",
        "",
        "Generated offline by `parkinsons_Motor/evaluation/pid_tuned_heldout.py`.",
        (
            f"Generated on `{prov['generated_on']}` | package `{prov['package_version']}` | "
            f"Python `{prov['python_version']}` | numpy `{prov['numpy_version']}` | "
            f"scipy `{prov['scipy_version']}`."
        ),
        "",
        "> **Simulation disclaimer:** All results below come from a synthetic Parkinson's",
        "> motor/DBS simulation environment. Simulated performance is **NOT clinical evidence**",
        "> and must not be interpreted as evidence of clinical safety, efficacy, or patient benefit.",
        "",
        "## Pre-Defined Split (Search vs. Held-Out)",
        "",
        "| Split | Task | Patient Profiles | Seeds | Seed Count | Notes |",
        "|---|---|---|---|---:|---|",
        (
            f"| Search (`pid_search`) | `{search['task_id']}` | "
            f"{', '.join(f'`{p}`' for p in search['profiles'])} | "
            f"`{search['seeds'][0]}-{search['seeds'][-1]}` | {search['num_seeds']} | "
            f"Cross-entropy search (training mean `{search.get('training_mean')}`) |"
        ),
        (
            f"| Held-out profiles | `{ev['task_id']}` | "
            f"{', '.join(f'`{p}`' for p in ev['heldout_profiles'])} | "
            f"`{ev['seeds'][0]}-{ev['seeds'][-1]}` | {ev['num_seeds']} | "
            "Profiles never seen during search; seeds disjoint from search and leaderboard |"
        ),
        (
            f"| In-search reference | `{ev['task_id']}` | "
            f"{', '.join(f'`{p}`' for p in ev['in_search_profiles'])} | "
            f"`{ev['seeds'][0]}-{ev['seeds'][-1]}` | {ev['num_seeds']} | "
            "Seen during search; evaluated on held-out seeds only |"
        ),
        "",
        (
            f"- Leaderboard seeds `{ev['excluded_leaderboard_seeds'][0]}-"
            f"{ev['excluded_leaderboard_seeds'][-1]}` are excluded from both search and this evaluation."
        ),
        f"- Task success threshold (`{ev['task_id']}`): `{threshold:.2f}`.",
        (
            f"- Committed `TUNED_SETTINGS` matches `{prov['pid_search_source']}`: "
            f"`{search.get('settings_match_committed')}`."
        ),
        "",
        "## Per-Profile Score Summaries",
        "",
        "Metrics match `outputs/eval/baselines.json`: mean grader score, two-sided 95% Student-t CI,",
        "sample count (`n`), range, and episode success count.",
        "",
    ]

    for profile_id in profiles:
        split_label = "held-out" if profile_id in ev["heldout_profiles"] else "in-search reference"
        lines.extend(
            [
                f"### Profile: `{profile_id}` ({split_label})",
                "",
                "| Policy | Kind | Score [95% CI] | Success |",
                "|---|---|---|---:|",
            ]
        )
        for policy_name, res in report["results"].items():
            s = res["profiles"][profile_id]
            kind = "oracle" if res["privileged"] else "deployable"
            lines.append(
                f"| `{policy_name}` | {kind} | {_fmt_summary(s)} | {s['successes']}/{s['n']} |"
            )
        lines.append("")

    if report["comparisons"]:
        ref_keys = [
            key
            for key in ("vs_pid", "vs_safety_aware", "vs_heuristic", "vs_const_mid", "vs_no_dbs")
            if any(key in row for row in report["comparisons"].values())
        ]
        headers = [k.replace("vs_", "`pid_tuned - ") + "`" for k in ref_keys]
        lines.extend(
            [
                "## `pid_tuned` Mean Score Deltas vs. Baselines",
                "",
                "| Profile | Split | `n` | `pid_tuned` mean | " + " | ".join(headers) + " |",
                "|---|---|---:|---:|" + "---:|" * len(ref_keys),
            ]
        )
        for profile_id in profiles:
            split_label = "held-out" if profile_id in ev["heldout_profiles"] else "in-search"
            tuned_s = report["results"]["pid_tuned"]["profiles"][profile_id]
            deltas = " | ".join(f"{report['comparisons'][profile_id][k]:+.3f}" for k in ref_keys)
            lines.append(
                f"| `{profile_id}` | {split_label} | {tuned_s['n']} | "
                f"{tuned_s['mean']:.3f} | {deltas} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Reproduction Command",
            "",
            "Run from `parkinsons_Motor/` (fully offline, deterministic, CPU-only):",
            "",
            "```bash",
            prov["reproduction_command"],
            "```",
            "",
            "## Limitations",
            "",
            "- **Simulated performance is NOT clinical evidence.** The environment is a simplified,",
            "  stylized mathematical model anchored to synthetic trajectories; scores do not validate",
            "  therapeutic benefit, safety, or generalizability to real Parkinson's patients.",
            "- **Small profile library.** Only four static synthetic profiles exist in",
            "  `PROFILE_REGISTRY` (`balanced`, `fragile`, `responsive`, `refractory`), so held-out",
            "  testing covers three unseen parameter presets rather than a diverse clinical cohort.",
            "- **Fixed task dynamics.** All episodes use the `hard` task horizon (150 steps), event",
            "  profile (`long_horizon`), sensor noise (`0.050`), and threshold (`0.42`). Transfer to",
            "  other tasks, sensor failure modes, or unmodeled physiological drift is not tested here.",
            "- **Single search checkpoint.** Only the committed `TUNED_SETTINGS` vector searched on",
            "  `hard`/`refractory` seeds `1000-1031` is evaluated; multi-seed search variance is not",
            "  estimated.",
            "- **Limited seed count.** Using `n=10` held-out seeds per profile provides directional",
            "  estimates with Student-t confidence intervals, not high-powered statistical testing.",
            "- **Oracle baseline.** `reference` reads hidden ground-truth state and is included only",
            "  as a diagnostic reference, not as a deployable competitor.",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(report: dict[str, Any], out: Path) -> tuple[Path, Path, Path]:
    """Write ``<out>.json``, ``<out>.csv``, and ``<out>.md``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    json_path = out.with_suffix(".json")
    csv_path = out.with_suffix(".csv")
    md_path = out.with_suffix(".md")

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["episodes"])
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, csv_path, md_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--task", default=SEARCH_TASK_ID)
    parser.add_argument("--policies", nargs="+", default=list(DEFAULT_POLICIES))
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=[f"{HELDOUT_SEEDS[0]}-{HELDOUT_SEEDS[-1]}"],
        help="held-out seeds or ranges (default: 2000-2009)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="output path prefix for <out>.json, <out>.csv, and <out>.md",
    )
    args = parser.parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds)
    except SeedSpecError as exc:
        parser.error(str(exc))

    report = evaluate_heldout_profiles(
        task_id=args.task,
        policies=args.policies,
        seeds=seeds,
    )
    written = write_report(report, args.out)
    print(to_markdown(report))
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
