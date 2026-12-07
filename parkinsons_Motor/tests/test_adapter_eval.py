"""The adapter-vs-base evaluator, end to end with a stub model (no GPU)."""

import json

import pytest

from parkinsons_Motor.tasks.registry import TASK_REGISTRY
from parkinsons_Motor.training.adapter_eval import load_rows, main, summarise


@pytest.fixture(scope="module")
def dry_run_dir(server_url, tmp_path_factory):
    out = tmp_path_factory.mktemp("adapter_eval") / "run"
    main(["--dry-run", "--env-url", server_url, "--out", str(out),
          "--tasks", "easy", "medium", "--seeds", "101", "202"])  # fmt: skip
    return out


def test_dry_run_plays_every_paired_episode_in_full(dry_run_dir):
    rows = load_rows(dry_run_dir / "results.jsonl")
    assert len(rows) == 2 * 2 * 2  # tasks x seeds x variants
    for r in rows:
        assert r["n_steps"] == TASK_REGISTRY[r["task_id"]].n_steps
        assert not r["truncated"]
        assert r["grader_score"] > 0.0


def test_summary_pairs_the_variants_by_seed(dry_run_dir):
    summary = json.loads((dry_run_dir / "summary.json").read_text(encoding="utf-8"))
    easy = summary["results"]["easy"]
    assert easy["trained"]["n"] == easy["base"]["n"] == 2
    # The stub answers the same for both variants, so every paired difference is 0.
    assert easy["paired_difference"]["per_seed"] == [0.0, 0.0]
    assert summary["meta"]["protocol"]["max_turns"] == "full task length"


def test_a_rerun_skips_recorded_episodes(dry_run_dir, server_url):
    before = (dry_run_dir / "results.jsonl").read_text(encoding="utf-8")
    main(["--dry-run", "--env-url", server_url, "--out", str(dry_run_dir),
          "--tasks", "easy", "medium", "--seeds", "101", "202"])  # fmt: skip
    assert (dry_run_dir / "results.jsonl").read_text(encoding="utf-8") == before


def test_merge_combines_per_gpu_runs(dry_run_dir, tmp_path):
    rows = load_rows(dry_run_dir / "results.jsonl")
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in rows if r["seed"] == 101))
    b.write_text("".join(json.dumps(r) + "\n" for r in rows if r["seed"] == 202))
    main(["--merge", str(a), str(b), "--out", str(tmp_path / "merged")])
    merged = json.loads((tmp_path / "merged" / "summary.json").read_text(encoding="utf-8"))
    assert merged["results"]["medium"]["paired_difference"]["n"] == 2


def test_paired_difference_counts_seeds_the_adapter_wins():
    rows = [
        {"variant": v, "task_id": "easy", "seed": s, "grader_score": g,
         "episode_success": False, "invalid_count": 0}
        for v, s, g in [("trained", 1, 0.7), ("base", 1, 0.8), ("trained", 2, 0.9), ("base", 2, 0.6)]
    ]  # fmt: skip
    diff = summarise(rows)["easy"]["paired_difference"]
    assert diff["per_seed"] == pytest.approx([-0.1, 0.3])
    assert diff["trained_better"] == 1
