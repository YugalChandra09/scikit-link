# Numerical accuracy of grouped sample standard deviation

Main at 2285f3e accumulates the group mean using a sum of unshifted readings.
Development diagnostic: the two distinct float64 readings 1e16 and
1e16 + 2 have sample standard deviation sqrt(2). A constant group must have
standard deviation zero at any finite offset. Test a vectorized two-pass
calculation using a group-local origin. Preserve sample denominator n−1,
cutoff visibility, missing groups and the sklearn interface.

Freeze the implementation before evaluating three unseen generator seeds
14651, 14652 and 14653. Use 2,048 independent entities, 32 readings each;
compare the same population with and without an exactly representable 2^50
offset. Draw integer-valued signals with entity-specific spread (1–4),
10% missing at random, plus a strict day-24 cutoff that hides the last eight
readings. Score classification (spread at least 3, average precision) and
regression (spread, RMSE). Use the same random 75/25 split by entity at
seed 601, LightGBM with 100 trees, one CPU thread and no tuning. Run each
variant in a fresh process, with two reversed-order timing repetitions. Keep
the feature matrix to std alone in this mechanism check. Reuse the project's
wide classification and history regression generators with their full default
catalogs and these same three new seeds as ordinary-data controls. Compare
the implementations using paired feature, fit and predict latency and peak
absolute RSS separately. Evaluate against the standard-library statistics.stdev
reference calculated from visible, finite observations. Check exactly missing,
constant and singleton groups and per-query isolation.

Require agreement with the reference within 1e-12 relative or absolute error
in every generated group and invariance of the shifted/ordinary std-only
features, predictions and scores. Flag a loss above 1% relative on either
ordinary full-catalog metric or over 15% median paired fit-plus-predict
slowdown on either family. Report differences on each scenario. The target
here is a correctness property, not an increase in leaderboard rank.

## Results

At the large offset, main exceeded the specified tolerance in 5,736 of the
6,138 groups with a defined standard deviation across the three seeds. Each
entity is counted once, irrespective of how often its spread was scored.
The largest absolute error was 0.76613 in the original units. The centered
implementation had zero out-of-tolerance groups and maximum absolute error
3.56e-15 or less at either origin. Its feature matrices, predictions and
scores were bit-identical across the two origins. On the separate
100,000-identical-readings diagnostic at 1e16, the public featurizer changed
from 26,848.13424 to exactly zero. This initial revision still overflowed
when squaring an exceptionally large within-group range. The
[extreme-scale follow-up](extreme-scales.md) evaluates a selective fix.
Differences already rounded away in the inputs remain unrecoverable.

Quality is mean ± population standard deviation over three independent seeds.
Timings are median milliseconds, main → candidate, over six observations
per variant. Fit includes feature construction and learner fit. Predict
includes transforming the query rows. RSS is the median of the largest
sampled absolute phase peak per run.

| Workload | Score (main → centered) | Features (ms) | Fit incl. features (ms) | Predict (ms) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Std only, zero, AP ↑ | 0.99956 ± 0.00018 → 0.99955 ± 0.00018 | 17.5 → 19.1 | 53.5 → 51.2 | 6.3 → 6.2 | 199.8 → 200.0 |
| Std only, large, AP ↑ | 0.99953 ± 0.00014 → 0.99955 ± 0.00018 | 18.9 → 21.1 | 56.2 → 61.3 | 6.4 → 6.4 | 200.2 → 200.0 |
| Std only, zero, RMSE ↓ | 0.19716 ± 0.00299 → 0.19730 ± 0.00331 | 19.8 → 20.1 | 74.4 → 69.5 | 8.3 → 7.5 | 200.3 → 199.5 |
| Std only, large, RMSE ↓ | 0.20125 ± 0.00389 → 0.19730 ± 0.00331 | 18.8 → 19.0 | 62.8 → 66.8 | 7.6 → 7.5 | 199.9 → 200.5 |
| Wide, AP ↑ | 0.78345 ± 0.01021 → 0.78345 ± 0.01021 | 96.7 → 97.8 | 270.2 → 274.3 | 40.9 → 42.1 | 248.8 → 248.9 |
| History, RMSE ↓ | 0.42490 ± 0.00070 → 0.42490 ± 0.00070 | 215.5 → 213.8 | 878.5 → 890.5 | 86.8 → 84.5 | 317.5 → 316.7 |

A positive paired change means a slower candidate. Each pair uses the same
seed and repeat; two repetitions exchange execution order. The wide control
has 5,000 entities, 1,024 categories and two relationship hops. History
has 10,000 entities, eight categories, two hops and a temporal cutoff.

| Workload | Median paired fit + predict change | Range over six pairs |
| --- | ---: | ---: |
| Std only, zero, AP ↑ | +3.84% | -20.00% to +15.11% |
| Std only, large, AP ↑ | +5.74% | -20.15% to +13.96% |
| Std only, zero, RMSE ↓ | -10.94% | -34.17% to +4.02% |
| Std only, large, RMSE ↓ | +5.43% | -8.38% to +35.58% |
| Wide, AP ↑ | +0.36% | -19.26% to +63.65% |
| History, RMSE ↓ | +0.95% | -3.09% to +7.00% |

Both ordinary controls passed their preregistered accuracy and median
runtime bounds. Individual comparisons varied substantially. Neither the
timings nor the RSS measurements establish a general performance gain.
[Phase timings, RSS and digests](observations.jsonl)

### Real-data checks on the frozen implementation

| Task and metric | Main | Centered std | Existing reference |
| --- | ---: | ---: | ---: |
| PKDD99 loan default, ROC AUC ↑ | 0.92792 ± 0.04407 | 0.92792 ± 0.04407 | 0.93505, manual features + XGBoost |
| MovieLens low-rating classification, AP ↑ | 0.31945 ± 0.03070 | 0.31826 ± 0.03534 | 0.39261, smoothed historical rate |
| MovieLens next-rating regression, RMSE ↓ | 1.13535 ± 0.08575 | 1.12797 ± 0.08090 | 1.05577, smoothed historical mean |

PKDD99 reused the 25 published folds, split digest and previously selected
learner settings. Predictions matched bit for bit in all 25 folds. Dispersion
here is the population standard deviation over overlapping folds. The
original benchmark treats the undated `disp` and `order` tables as static,
so it cannot verify their point-in-time availability in a deployment.
[Published PKDD99 comparisons](../../results/pkdd99__loan_default.json) ·
[Paired fold measurements](pkdd99.jsonl)

MovieLens reused four chronological 14-day windows. AP improved in two and
declined in two, including 0.26778 → 0.25755 at the last origin. RMSE improved
in all four. The changed floating-point features yielded different prediction
digests on all eight tasks/windows. Both historical reference metrics
outperformed both model variants on average. Four separate origin audits
checked that masking future ratings, adding a rating exactly at cutoff or
assigning it to another film left the probed features unchanged. Moving
the rating one second before cutoff on the correct film changed the features.
These are compatibility and leakage checks on previously studied datasets.
No code or settings were selected from them.
[MovieLens reference, data and split protocol](../aggregation/movielens.md) ·
[Paired window measurements](movielens.jsonl)

### Reproduction

The estimator revisions are `2285f3e` and `0b6646e`. The protocol was
committed at `fd80f4b` before implementing the change. Both variants used
the same Linux cloud machine (Intel Xeon Platinum 8573C, 16 GiB cgroup),
Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1,
LightGBM 4.7.0 and psutil 7.2.2. The harness pins the four BLAS/learner
thread limits to one. The commands below pin processor affinity on Linux.
Other tasks on this shared instance can affect timing. RSS is the absolute
process peak sampled every 5 ms, including entry and exit of each phase;
short-lived allocations can fall between samples.

From the root of this branch, use the locked benchmark environment and fresh
output paths. The runner starts a new process for every observation. Run
the checker without Python's `-O` option so its assertions are active.

```sh
git worktree add --detach ../std-base 2285f3e
git worktree add --detach ../std-candidate 0b6646e
taskset -c 2 .venv/bin/python -m benchmarks.experiments.stable_std.replay ../std-base ../std-candidate ../std-runs.jsonl
.venv/bin/python -m benchmarks.experiments.stable_std.check ../std-runs.jsonl
```

For the real-data checks, select the import source from each worktree in turn
with `PYTHONPATH=<worktree>/src:.` on Linux. Run
`benchmarks/experiments/aggregation/matched.py pkdd99 loan_default --cache <cache>`
and `benchmarks/experiments/aggregation/movielens.py <ml-100k.zip> <origin> <task> <variant>`
from this branch with the same Python environment and one thread.
MovieLens origins are 0 through 3, tasks are `classification` and `regression`,
and variants are `base` and `candidate`. Append `--audit` to the candidate
classification command at each origin to reproduce the leakage checks.
