# Does packing histogram indices directly change forest fit time or peak RSS?

## Frozen protocol

Compare main de50116391994ad7ab0074e6537d443237340ec4 with a single change
in NumPy split search. For uncompressed batches, write each block's row-major
histogram indices into the final buffer using column offsets and the shared
missing bin. Leave compressed batches, fitting budgets, arithmetic, bin choice
and compiled kernels untouched. Freeze the code before reserved outcomes.

Development profiling of 8 trees on 12,000 rows with 64 Gaussian features
(seed 931) found that the NumPy batch histogram path took 0.67 s of a 1.06 s
fit. Prior classification profiles on digits and PKDD99 also identified batch
histograms; warmed Numba spent much less time there.

Run fresh processes on one CPU, one BLAS/OpenMP thread, in opposite orders for
two repetitions per seed. Reserve seeds 38201, 38202, 38203. Use 8 trees at
depth four and the NumPy backend on all tasks. Keep model and split seeds
matched within pairs. Compare fit and prediction latency, absolute peak RSS,
prediction and leaf-index digests, and quality.

- Broad numeric regression: 18,000 rows, 80 columns with varying cardinality,
  about 4% missing, independent test rows (25%), positive nonuniform weights.
  Use RMSE. This synthetic workload tests memory pressure as well as quality.
- UCI HAR: the public 561 engineered features of the original subject-disjoint
  train/test split. Keep IDs out of the forest. Score macro F1. Seeds vary
  the forest; they do not create three independent test sets.
- Temporal relational regression: the public mixed-signal relational generator,
  1,200 owners, 0–12 child rows, depth two, 5% missing. Hold out 25% of owners.
  Score RMSE, require solo versus batched prediction equality on every task
  and run the existing cutoff boundary/leakage contracts. Use max_conditions=0.

Use the same-depth and same-size sklearn forest on the same inputs for the
two flat tasks. For promotion require identical predictions, leaf assignments
and scores within each pair, and either a median paired fit RSS saving of at
least 8 MiB or a median fit speedup of at least 8% on broad regression.
No other task may exceed a median paired 15% fit slowdown. Report all times
and memory deltas, including regressions. For isolation, exercise full and
compressed batches with an independent per-column histogram oracle; compare
the original and candidate on weights, missing values and ties. Run public
NumPy/Numba equivalence tests. These criteria establish scope and engineering
value, not a leaderboard result.

## Matched public-estimator results

Candidate 202a75a met the preregistered criteria. Wide regression saved a
median 33.59 MiB of paired peak fit RSS (30.80–35.79 MiB in every pair),
and its median fit time fell 9.89%. The real HAR dataset showed essentially
unchanged peak fit RSS. All 18 pairs had identical bytes for held-out
predictions and leaf assignments. Reported scores are mean ± population SD
across the three seeds. HAR varies the model seed on the same held-out people.

| Task | Train / test rows | Baseline and candidate | Matched sklearn forest |
| --- | ---: | ---: | ---: |
| wide | 13,500 / 4,500 | 1.49332 ± 0.00569 | 1.49434 ± 0.00652 |
| har | 7,352 / 2,947 | 0.84249 ± 0.01178 | 0.83830 ± 0.00439 |
| temporal | 900 / 300 | 1.79573 ± 0.07645 | — |

HAR uses macro F1 and both regressions use RMSE. The sklearn comparisons
use the same eight trees, depth, feature matrix, sample weights, seed and
partition. On HAR, a previously measured 100-tree LightGBM scored 0.9313
on these engineered features at a different budget; see the
[HAR protocol and results](../robust_dispersion/README.md).

Baseline → candidate values below are medians over six processes per version.
Fit includes feature construction; predict uses the entire held-out batch.
Absolute process RSS is sampled every 5 ms and at phase boundaries. Predict
RSS includes memory retained after fitting, so a lower prediction-phase
peak alone does not show that prediction allocates fewer bytes.

| Task | Fit (ms) | Predict (ms) | Fit peak RSS (MiB) | Predict peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| wide | 1284.77 → 1152.27 | 9.42 → 8.99 | 343.78 → 309.33 | 249.06 → 248.86 |
| har | 1478.26 → 1410.67 | 31.76 → 32.01 | 470.51 → 471.32 | 412.29 → 399.01 |
| temporal | 308.50 → 301.42 | 6.23 → 6.70 | 247.85 → 244.40 | 231.19 → 231.30 |

Paired candidate-minus-baseline changes are median [minimum, maximum].
Short prediction timings varied in both directions; prediction code was
identical across the two revisions.

| Task | Fit time (%) | Predict time (%) | Fit RSS (MiB) | Predict RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| wide | -9.89 [-31.77, -0.59] | +3.79 [-51.54, +10.95] | -33.59 [-35.79, -30.80] | -0.86 [-8.25, +1.97] |
| har | -9.04 [-40.13, +15.20] | +2.94 [-22.46, +27.97] | +0.51 [-0.36, +2.13] | -13.29 [-14.06, -12.36] |
| temporal | -2.29 [-23.85, +9.13] | +2.35 [-22.98, +11.27] | -3.50 [-4.41, -1.23] | +0.03 [-0.83, +2.21] |

## Reproduce

Use the locked benchmark dependencies and set up the HAR inputs with the
[original preparation script](../robust_dispersion/prepare.py). From the
reporting checkout run the following, pinning the launcher to one CPU:

```sh
python -m benchmarks.experiments.histogram_indices.replay BASE_CHECKOUT CANDIDATE_CHECKOUT new-results.jsonl HAR_INPUT_DIR
python -m benchmarks.experiments.histogram_indices.oracle
```

The runner selects each checkout's source in a fresh worker and sets one
BLAS/OpenMP thread. [All 36 observations](./observations.jsonl) contain the
source revision, seeds, split digests, scores, leaf and prediction digests.
The per-column oracle also checked 216 comparisons across NumPy integer code
widths, missing values, weights and full/compressed batches, plus four tied
cuts. The public NumPy/Numba forest equivalence suite passed all nine cases.
Numba uses a separate compiled search for supported criteria; these
timings do not establish an improvement on warmed Numba.

Measurements used logical CPU 0 of an Intel Xeon Platinum 8573C on x86-64
Linux, Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1 and
psutil 7.2.2. Other local checks used different CPU affinity while sharing
the host and its four-core quota.

## Published relational benchmark replay

As a supplemental compatibility check, replay the existing
[16-tree PKDD99 forest](../skewed_bins/pkdd.py) at its frozen budget on seed
0, folds 1 and 2. Both revisions gave identical default-risk probabilities for
all 273 test loans across both reversed-order repetitions. The folds had
already appeared in the repository and served only as historical controls.
Costs are median values before → after. The two dated tables respect loan
cutoffs and the published protocol treats undated tables as static.

| Fold | Test loans | ROC AUC | AP | Fit (ms) | Predict (ms) | Fit RSS (MiB) | Predict RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 137 | 0.79416 | 0.55802 | 189.25 → 191.04 | 14.07 → 12.99 | 506.25 → 506.28 | 506.25 → 505.79 |
| 2 | 136 | 0.93774 | 0.71936 | 284.96 → 254.03 | 13.79 → 20.22 | 506.18 → 506.04 | 505.80 → 506.04 |

The published manual-feature LightGBM reference scores 0.92200 and 0.97906
ROC AUC on those folds at a different training budget. Run the linked worker
with `CACHE_DIR 1` or `CACHE_DIR 2`, one thread, once per source and order.
[All eight phase measurements](./pkdd.jsonl).

## Isolated batch comparison

After freezing the estimator, run the histogram scorer alone on 1,048,576
codes, 32 columns per block, weighted regression and 256 possible codes.
Four blocks of 8,192 rows exercise full batches. For the compressed path,
1,024 blocks of 32 rows keep the total number of codes the same. Compare
revisions **within** each shape. All gains, bins and missing sides had
identical digests. Values are medians over two reversed-order pairs on each
of seeds 77047–77049.

| Batch path | Scoring (ms) | Absolute peak RSS (MiB) | Paired RSS saving, median [min, max] (MiB) |
| --- | ---: | ---: | ---: |
| full | 93.76 → 71.75 | 224.04 → 207.17 | +16.98 [+16.29, +23.68] |
| compressed | 293.25 → 303.28 | 326.16 → 326.82 | -0.59 [-0.88, -0.12] |

Run `python -m benchmarks.experiments.histogram_indices.kernel full SEED`
or replace `full` with `compressed`, with the same worker environment as
the estimator replay. [All 24 kernel observations](./kernel.jsonl).
