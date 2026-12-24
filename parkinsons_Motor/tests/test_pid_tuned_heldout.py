"""Offline tests for the pid_tuned held-out patient profile evaluation."""

from __future__ import annotations

import csv
import json

import pytest

from parkinsons_Motor.evaluation import pid_search, pid_tuned_heldout
from parkinsons_Motor.evaluation.evaluate import CSV_FIELDS
from parkinsons_Motor.patient_profiles import PROFILE_REGISTRY
from parkinsons_Motor.tasks.registry import TASK_REGISTRY


def test_default_split_is_disjoint_and_covers_all_profiles():
    pid_tuned_heldout.validate_split()

    search_profiles = set(pid_tuned_heldout.SEARCH_PROFILES)
    heldout_profiles = set(pid_tuned_heldout.HELDOUT_PROFILES)
    assert not (search_profiles & heldout_profiles)
    assert (search_profiles | heldout_profiles) == set(PROFILE_REGISTRY)

    assert not (set(pid_tuned_heldout.SEARCH_SEEDS) & set(pid_tuned_heldout.HELDOUT_SEEDS))
    assert not (set(pid_tuned_heldout.HELDOUT_SEEDS) & set(pid_search.EVALUATION_SEEDS))

    saved = json.loads(pid_search.JSON_PATH.read_text(encoding="utf-8"))
    assert tuple(saved["seeds"]) == pid_tuned_heldout.SEARCH_SEEDS
    assert tuple(TASK_REGISTRY[saved["task_id"]].patient_profile_ids) == (
        pid_tuned_heldout.SEARCH_PROFILES
    )


def test_validate_split_rejects_overlaps_and_unknown_profiles():
    with pytest.raises(ValueError, match="Unknown patient profile"):
        pid_tuned_heldout.validate_split(heldout_profiles=("does_not_exist",))

    with pytest.raises(ValueError, match="must not overlap search profiles"):
        pid_tuned_heldout.validate_split(
            search_profiles=("refractory",),
            heldout_profiles=("balanced", "refractory"),
        )

    with pytest.raises(ValueError, match="must not overlap search seeds"):
        pid_tuned_heldout.validate_split(eval_seeds=(1000, 2000))

    with pytest.raises(ValueError, match="must not overlap leaderboard seeds"):
        pid_tuned_heldout.validate_split(eval_seeds=(0, 2000))


def test_report_generation_is_deterministic_and_matches_schema(tmp_path):
    first = pid_tuned_heldout.evaluate_heldout_profiles(
        policies=("pid", "pid_tuned"),
        heldout_profiles=("balanced", "fragile"),
        in_search_profiles=("refractory",),
        seeds=(2000,),
    )
    second = pid_tuned_heldout.evaluate_heldout_profiles(
        policies=("pid", "pid_tuned"),
        heldout_profiles=("balanced", "fragile"),
        in_search_profiles=("refractory",),
        seeds=(2000,),
    )

    assert first["episodes"] == second["episodes"]
    assert first["results"] == second["results"]
    assert len(first["episodes"]) == 2 * 3 * 1

    json_path, csv_path, md_path = pid_tuned_heldout.write_report(first, tmp_path / "report")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["split"]["evaluation"]["heldout_profiles"] == ["balanced", "fragile"]
    assert payload["split"]["search"]["profiles"] == ["refractory"]
    assert payload["comparisons"]["balanced"]["vs_pid"] == pytest.approx(
        payload["results"]["pid_tuned"]["profiles"]["balanced"]["mean"]
        - payload["results"]["pid"]["profiles"]["balanced"]["mean"]
    )

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == CSV_FIELDS
        rows = list(reader)
    assert len(rows) == 6
    assert {row["patient_profile_id"] for row in rows} == {"balanced", "fragile", "refractory"}

    md = md_path.read_text(encoding="utf-8")
    assert "## Pre-Defined Split (Search vs. Held-Out)" in md
    assert "## Reproduction Command" in md
    assert pid_tuned_heldout.REPRODUCTION_COMMAND in md
    assert "## Limitations" in md
    assert "NOT clinical evidence" in md
    assert "n=1" in md
