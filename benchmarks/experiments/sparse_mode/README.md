# Sparse categorical mode

## Prospective protocol

The sparse mode path currently sorts twice. Once equal category codes are
contiguous within each group, two segmented linear reductions should select
the most frequent code and break ties by the lowest code. Evaluate against
the engine of 0b23e94. Freeze the implementation before looking at held-out
results. Do not change thresholds or model defaults after evaluation.

Development profiling uses seed 7 only. Reserve seeds 7341, 7342 and 7343 for
four populations: 8,192 entities × 64 events with a uniform vocabulary of
4,096, the same fanout with a skewed vocabulary (Zipf exponent 1.5 capped
at 4,096), and the existing wide classification and history regression
generators with their default catalogs. The first two cases exercise a public
featurizer requesting mode on three categorical columns. The category catalog
also contributes its usual count and proportion features (63 columns in total). Fit it on
the training entities and transform reserved entities separately. Compare
all feature and prediction fingerprints exactly. For the mixed catalogs,
use the project's existing phase runner and its unmodified fixed learner,
split seed and quality metrics. For the focused cases use the same 75/25
entity split seed, 100-tree one-thread LightGBM, and report held-out average
precision. Labels depend on the entity's historical composition.

Repeat every variant twice per seed in fresh processes pinned to one CPU,
reversing order between repeats. Compare paired end-to-end fit and predict,
training feature time, and absolute RSS. Proceed only if the median paired
training feature time improves by at least 10% on both focused populations
and median paired total fit plus prediction cost regresses by at most 10%
on either mixed population. Report RSS, phase timings, scatter and gaps.
Any semantic mismatch rejects the change. No leaderboard or repeated tuning
on these validation seeds.

## Outcome

All 24 base/candidate pairs had identical training features, splits, predictions
and scores. Training feature time improved by a median of 34.4% on uniform
categories and 13.5% on skewed categories, meeting the predeclared 10% threshold
on both. Total fit plus prediction time improved by a median of 6.6% on wide
classification and 8.9% on historical regression. The low-cardinality history
workload uses the unmodified dense path. Its timing difference, particularly
during the identical learner fit, should be treated as measurement variation.

Each cell below gives base → candidate. Times are means in milliseconds across
six observations per version. The RSS column is the mean maximum of the three
sampled absolute phase peaks in MiB. Quality is mean ± population standard
deviation over three independent population seeds. Repetitions contribute
timing data and do not add independent quality observations.

| Population | Features (ms) | Fit incl. features (ms) | Predict (ms) | RSS (MiB) | Quality |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 629 → 417 | 727 → 512 | 189 → 135 | 349.4 → 345.1 | AP 0.240 ± 0.009 |
| Skewed | 352 → 307 | 527 → 479 | 115 → 101 | 306.2 → 305.1 | AP 0.246 ± 0.013 |
| Wide | 78 → 66 | 195 → 179 | 33 → 32 | 252.0 → 251.9 | AP 0.807 ± 0.012 |
| History | 143 → 130 | 600 → 536 | 59 → 56 | 319.9 → 320.4 | RMSE 0.429 ± 0.006 |

Across six paired observations, uniform feature time improved by 25.2–43.5%.
Skewed feature time ranged from a 20.2% improvement to a 3.2% regression.
One wide-catalog prediction was 41.1% slower than its paired baseline. RSS
savings were largest on the uniform case. These are generated workloads on
one cloud CPU, and provide no evidence of improved statistical accuracy.
The sparse path preserves the same set of visible events, missing masks,
and smallest-code tie break. The existing integration oracle exercises both
dense and sparse vocabularies, including ties, missing groups, duplicate
queries and temporal cutoffs.

## Reproduction

Use the locked Python 3.12 benchmark environment described in the
[aggregation experiment](../aggregation/README.md#reproduce). This run used
the same Xeon Platinum 8573C, NumPy 2.5.5, scikit-learn 1.9.1, LightGBM 4.7.0
and psutil 7.2.2. Baseline and candidate run from independent source worktrees
with one pinned Linux CPU and the same thread settings. The runner rotates
method order, uses a fresh process per observation and writes the actual
imported revision into every record. The raw records include per-phase absolute
RSS, increases above entry, all split and prediction digests, and raw timings.
The Git commits below retain the exact code that produced these observations.

```sh
git worktree add --detach ../mode-base 0b23e94
git worktree add --detach ../mode-candidate 69dff3f
taskset -c 2 .venv/bin/python -m benchmarks.experiments.sparse_mode.replay ../mode-base ../mode-candidate ../sparse-mode.jsonl
```

[Raw measurements](observations.jsonl)

[Peak RSS with mostly empty query groups and bounded scratch space](empty-groups.md)
