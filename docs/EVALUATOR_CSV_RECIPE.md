# Recipe: summarize evaluator CSV results (standard library only)

When you run `parkinsons_Motor.evaluation.evaluate` with `--out <path>`, it writes one row per
episode to the CSV path derived with `Path.with_suffix(".csv")`. The last suffix is replaced: for
example, `--out results` writes `results.csv`, while `--out results.json` also writes `results.csv`
(not `results.json.csv`). The CSV columns are
`policy,privileged,task_id,seed,patient_profile_id,score,success,n_steps,total_reward`. This recipe
groups those rows by `(policy, task_id)` using only Python's standard library (`csv.DictReader`),
without `pandas` or recomputing confidence intervals.

The summary accepts UTF-8 with or without a byte order mark. Each required column
(`policy`, `task_id`, `score` and `success`) must appear exactly once in the header.
Extra columns are ignored. A missing or repeated required column is reported on line 1,
even when there are no data rows.

## Output paths

`report_paths()` derives both report files from `--out` by calling `Path.with_suffix(".json")` and
`Path.with_suffix(".csv")`. It replaces the last suffix instead of appending `.csv` to `.json` (so
you never get `results.json.csv`), and it treats `--out` as a file path rather than a directory name:

| `--out` argument | JSON output | CSV output |
|---|---|---|
| `--out results` | `results.json` | `results.csv` |
| `--out results.json` | `results.json` | `results.csv` |
| `--out nested/run.v1` | `nested/run.json` | `nested/run.csv` |

## Script

Run [scripts/summarize_eval_csv.py](../scripts/summarize_eval_csv.py) from the repository root.
Each row counts as one run. The script sorts the groups by policy and task, then prints the
mean score and the fraction of successful runs for each group.

To compare policies on one task, run `python scripts/summarize_eval_csv.py synthetic_eval.csv --task easy`.
The task ID must match exactly. The script still validates every row and reports when no rows
match the requested task. Omit `--task` to summarize all tasks.

The `success` column contains text. In Python, `bool("False")` is `True` because the string is
nonempty. The script instead matches `True` and `False` explicitly, ignoring case and surrounding
whitespace. Other values stop the script with an error identifying the CSV line.

## Example 1: synthetic CSV

The numbers below are **synthetic** sample values for illustration only (not benchmark or leaderboard results). Save as `synthetic_eval.csv`:

```csv
policy,privileged,task_id,seed,patient_profile_id,score,success,n_steps,total_reward
const_mid,False,easy,0,p0,0.580,True,36,21.4
const_mid,False,easy,1,p1,0.520,False,36,18.9
heuristic,False,easy,0,p0,0.720,True,36,26.1
heuristic,False,medium,0,p0,0.540,True,72,38.0
heuristic,False,medium,1,p1,0.460,False,72,31.2
```

Run:

```bash
python scripts/summarize_eval_csv.py synthetic_eval.csv
```

Expected output:

```text
const_mid    | easy     | runs=2 | mean_score=0.550 | success=1/2 (50%)
heuristic    | easy     | runs=1 | mean_score=0.720 | success=1/1 (100%)
heuristic    | medium   | runs=2 | mean_score=0.500 | success=1/2 (50%)
```

## Example 2: empty (header-only) CSV

Save as `empty_eval.csv`:

```csv
policy,privileged,task_id,seed,patient_profile_id,score,success,n_steps,total_reward
```

Run:

```bash
python scripts/summarize_eval_csv.py empty_eval.csv
```

Expected output:

```text
No episode rows found.
```

## Compare two saved runs

From the repository root, pass the earlier report first and the later report second:

```bash
python scripts/compare_eval_csv.py before.csv after.csv > changes.csv
```

The script matches `(policy, task_id, patient_profile_id, seed)` regardless of row order.
For a `matched` row, `score_after_minus_before` is the second score minus the first.
For example, a synthetic change from `0.58` to `0.61` gives `0.03`. A key found in just
one file is labelled `before_only` or `after_only` with a blank difference, not zero.
A duplicate key in either file stops the comparison and identifies the file, line and key.

This is a descriptive comparison only. It does not test statistical significance or prove
that a policy improved.

## Privileged policy names in Markdown vs. JSON/CSV

The evaluator prints ` (oracle)` after a privileged policy name in the Markdown table
for human readers, while JSON and CSV keep the raw policy name and the privileged flag in
separate fields. Treat `reference` strictly as a privileged oracle reference, not a
deployable controller.

For **synthetic** illustration only, a privileged `reference` policy on `easy` looks like:

Markdown (`to_markdown`):

```markdown
Seeds: [0]. Mean score [95% CI], success rate.

| Policy | easy |
|---|---|
| reference (oracle) | 0.850 [0.850, 0.850], 100% |
```

JSON (`results` and `episodes`):

```json
{
  "results": {
    "reference": {
      "privileged": true,
      "tasks": {
        "easy": {
          "mean": 0.85,
          "ci95_low": 0.85,
          "ci95_high": 0.85,
          "success_rate": 1.0
        }
      }
    }
  },
  "episodes": [
    {
      "policy": "reference",
      "privileged": true,
      "task_id": "easy",
      "seed": 0,
      "patient_profile_id": "p0",
      "score": 0.85,
      "success": true,
      "n_steps": 36,
      "total_reward": 30.2
    }
  ]
}
```

CSV (`<out>.csv`):

```csv
policy,privileged,task_id,seed,patient_profile_id,score,success,n_steps,total_reward
reference,True,easy,0,p0,0.850,True,36,30.2
```

When summarizing or comparing CSV files, match on the raw `policy` name (`reference`)
and filter on `privileged` separately rather than looking for `reference (oracle)`.

For details on the oracle baseline, simulator scope, and grader weights, see
[LIMITATIONS.md](./LIMITATIONS.md) and [REWARD_DESIGN.md](./REWARD_DESIGN.md).
