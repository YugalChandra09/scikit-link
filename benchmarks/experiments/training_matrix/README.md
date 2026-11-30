# Can tree fitting reuse its normalized sample matrix?

## Prospective protocol

Main e9331e4. Development profile on 4,096 × 512 numeric inputs (seed 445):
the private distinct-row calculation peaked at 64.10 MiB of traced allocations
for a 16 MiB matrix. It stacked even a single matrix before sorting its row
bytes. Training also restacked every sample column into a value matrix even
when there were no relational expressions to append. The normalized sample
matrix is newly owned by fit. Test two independently reviewable steps:

1. Reuse contiguous float64 row keys when there is no entity/cutoff group to
   append; preserve bytewise group IDs and exact ordering for seeded learners.
2. Reuse the owned sample matrix as training values when no related columns
   are added. With related columns, stack the sample matrix and extra columns
   in their original order.

Freeze code before scoring. Use one CPU, one thread, reversed-order fresh
process repetitions, and seeds 91601, 91602 and 91603. Test main, step 1,
and both steps; rotate the first variant across seeds and reverse on repeat.
Use separate public fit/predict timers and sampled absolute RSS. Require
identical held-out predictions, terminal leaves and task scores on every
pair. Gate on at least 12 MiB of median paired peak fit RSS savings on the
wide duplicate workload and at most 15% median paired fit slowdown on every
task. Verify integer weights and duplicates, noncontiguous inputs, NaNs,
signed zero, and relational cases with and without sample-level features.

- Wide regression: 10,000 × 384 numeric inputs, 10% duplicate entities
  assigned to train/test together, continuous and rounded columns, missing
  values, positive integer weights. Use a quarter of unique source entities
  for holdout. Fit a depth-four 8-tree forest with max_features=24. Score RMSE.
- UCI HAR: use the existing engineered-feature worker and original held-out
  subjects, 8 trees, depth four, macro F1. This is a historical control.
- sklearn Wisconsin Diagnostic Breast Cancer: 75/25 stratified split, 8 trees,
  depth four, ROC AUC for malignancy. A distinct real data family controls
  for overhead on small matrices.
- Temporal relational regression: existing mixed-signal worker, entity-disjoint
  holdout, relational depth two, 5% missing, 8 trees, depth four, RMSE.
  Validate against strict-cutoff and solo/batched public estimator checks.

Use the same NumPy backend for timed runs; matrix preparation is shared
with compiled training. Include sklearn's matching forest on flat tasks.
Use an independent legacy byte-key oracle on alternate layouts for both the
IDs and the normalized weight. Keep all comparisons and negative results.

## Decision and ablation

Both changes met the frozen rule. All 24 main/candidate pairs matched bit for
bit on held-out predictions and leaf IDs. The grouping-only ablation matched
them too. In the following table, entries are medians of six runs in the
order main → grouping only → both changes. RSS is the absolute process peak
sampled every 5 ms, including memory retained from before the measured call.

| Task | Fit (ms) | Peak fit RSS (MiB) | Predict (ms) | Peak predict RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Duplicates | 647.04 → 626.37 → 623.31 | 369.31 → 344.93 → 346.25 | 32.11 → 30.79 → 31.33 | 314.93 → 315.45 → 314.41 |
| WDBC | 52.65 → 47.94 → 50.51 | 192.81 → 192.76 → 192.80 | 1.10 → 1.31 → 1.24 | 192.81 → 192.76 → 192.80 |
| HAR | 1088.08 → 1098.23 → 1101.99 | 464.43 → 442.37 → 441.32 | 33.99 → 30.77 → 31.50 | 399.47 → 399.73 → 367.75 |
| Temporal | 294.95 → 319.96 → 322.16 | 244.44 → 244.37 → 244.68 | 6.91 → 6.76 → 6.59 | 229.01 → 228.20 → 228.77 |

Paired effects compare the two full revisions within a seed and repetition.
Positive memory savings favor the candidate. The gate uses the median of
these differences. Subtracting the column medians above gives a different
statistic. Small prediction times varied in both directions, particularly
on WDBC. All timings include host and allocator variation.

| Task | Fit RSS saving in MiB, median [range] | Fit time change, %, median [range] | Shared quality, mean ± SD | Matched sklearn forest |
| --- | ---: | ---: | ---: | ---: |
| Duplicates, RMSE ↓ | +22.62 [17.88, 29.52] | −4.74 [−7.13, +14.97] | 1.70152 ± 0.06245 | 1.67734 ± 0.05897 |
| WDBC, ROC AUC ↑ | −0.29 [−0.57, +0.36] | −7.29 [−11.63, +8.88] | 0.97911 ± 0.00731 | 0.97254 ± 0.01071 |
| HAR, macro F1 ↑ | +28.05 [20.40, 37.61] | +1.07 [−8.74, +6.87] | 0.83739 ± 0.01083 | 0.83284 ± 0.00304 |
| Temporal, RMSE ↓ | +0.31 [−1.34, +1.10] | +1.73 [−16.32, +14.36] | 1.87977 ± 0.12501 | — |

Scores use one observation per seed and population SD. HAR uses the same
held-out subjects for all seeds. The comparison measures memory at fixed
quality. The sklearn controls differ in split search and provide context at
matched tree counts and depth. These results establish no leaderboard rank.

Most of the wide-table fit peak reduction already appears in the grouping
step. The second change removes the unconditional value copy when all
features are sample columns. It produces no consistent *additional* peak
fit saving here. The lower absolute predict RSS on HAR includes retained
training allocations. The prediction algorithm is unchanged.

## Reproduction and compatibility

Run from this reporting checkout using the locked benchmark dependencies.
Create separate source checkouts for main at `e9331e4`, the grouping-only
ablation at `483721d` and both changes at `789fac1`. For the HAR directory use
the [verified UCI data preparation](../robust_dispersion/prepare.py).

```sh
python -m benchmarks.experiments.training_matrix.replay BASE GROUP BOTH HAR_DIR new-results.jsonl
python -m benchmarks.experiments.training_matrix.check_keys
```

The [72 observations](./observations.jsonl) include per-phase wall time, RSS,
input split hashes, prediction and leaf hashes and full source revisions.
Workers ran on logical CPU 0 of an Intel Xeon Platinum 8573C, x86-64 Linux,
Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1 and psutil
7.2.2. Pin the launcher to one logical CPU. Other local checks used separate
logical CPUs under the same four-core quota. Timings cover the NumPy backend.

The byte-key oracle passed 20 layout/group/weight cases, including empty
feature matrices, signed zeros and two different NaN payloads. Across three
caller array layouts the public decision tree accepted read-only input and
retained identical predictions when the original training buffer was overwritten
after fit. Existing tests cover strict cutoff exclusion, equivalence of
integer weights and repeated rows, and NumPy/Numba forest parity.

For the development input, run
`python -m benchmarks.experiments.training_matrix.profile_fit` with each
source checkout first on `PYTHONPATH`. Two fresh processes per revision
ran in forward and reverse order on CPU 1. The traced peak of the distinct-row
call fell from 64.10 to 48.10 MiB at step one and stayed at 48.10 MiB with
both changes. Matrix preparation inside the profiled public fit took
524–650 ms on main, 589–750 ms at step one and 587–621 ms with both changes.
These overlapping ranges do not establish a preparation-time speedup.

## Real relational control

The existing [PKDD99 loan-default worker](../skewed_bins/pkdd.py) checks
account-disjoint splits and excludes the loan table and outcome from inputs.
Dated events are cutoff-filtered. The benchmark treats undated tables as
static. Replaying historical seed 0, folds 1 and 2, the 16-tree forest
produced identical probabilities on all 273 held-out loans. These folds had
appeared in earlier work and serve as compatibility checks. Across two
reversed-order pairs per fold the peak fit RSS barely changed.

| Fold | ROC AUC | Average precision | Fit (ms) | Predict (ms) | Peak fit RSS (MiB) | Peak predict RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.79416 | 0.55802 | 200.55 → 196.90 | 14.48 → 13.78 | 506.81 → 507.02 | 506.82 → 506.67 |
| 2 | 0.93774 | 0.71936 | 212.53 → 205.00 | 14.67 → 14.25 | 507.38 → 507.81 | 507.38 → 507.82 |

Run the worker with `CACHE_DIR 1` or `CACHE_DIR 2` in each source environment.
The [eight raw observations](./pkdd.jsonl) include train and test split hashes.
The repository's [manual-feature LightGBM reference](../../results/pkdd99__loan_default.json)
achieved ROC AUC of 0.92200 and 0.97906 on these folds with a different budget.
