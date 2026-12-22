"""Summarize evaluator CSV episodes by policy and task."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def parse_csv_bool(raw: str) -> bool:
    """Parse CSV boolean strings explicitly (bool('False') is True in Python)."""
    val = raw.strip().lower()
    if val == "true":
        return True
    if val == "false":
        return False
    raise ValueError(f"unexpected boolean value: {raw!r}")


def summarize_csv(path: Path, task: str | None = None) -> None:
    groups: dict[tuple[str, str], list[tuple[float, bool]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, strict=True)
        try:
            header = reader.fieldnames
            if header is not None:
                for field in ("policy", "task_id", "score", "success"):
                    count = header.count(field)
                    if count == 0:
                        raise ValueError(f"line 1: missing {field}")
                    if count > 1:
                        raise ValueError(f"line 1: duplicate {field}")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"line {reader.line_num}: row length does not match header")
                try:
                    score = float(row["score"])
                    if not math.isfinite(score):
                        raise ValueError(f"score must be finite: {row['score']!r}")
                    success = parse_csv_bool(row["success"])
                except ValueError as exc:
                    raise ValueError(f"line {reader.line_num}: {exc}") from exc
                if task is not None and row["task_id"] != task:
                    continue
                groups[(row["policy"], row["task_id"])].append((score, success))
        except csv.Error as exc:
            line = reader.line_num or 1
            raise ValueError(f"{path}:{line}: {exc}") from exc

    if not groups:
        if task is None:
            print("No episode rows found.")
        else:
            print(f"No episode rows found for task {task!r}.")
        return

    for (policy, task_id), entries in sorted(groups.items()):
        runs = len(entries)
        mean_score = sum(score for score, _ in entries) / runs
        successes = sum(1 for _, ok in entries if ok)
        success_frac = successes / runs
        print(
            f"{policy:12s} | {task_id:8s} | runs={runs} | "
            f"mean_score={mean_score:.3f} | success={successes}/{runs} ({success_frac:.0%})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="evaluator CSV file")
    parser.add_argument("--task", help="Only summarize rows with this exact task_id")
    args = parser.parse_args()
    try:
        summarize_csv(args.csv_path, task=args.task)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
