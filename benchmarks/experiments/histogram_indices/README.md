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
