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
