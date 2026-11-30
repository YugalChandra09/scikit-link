# Can an overflow in a group's sum invalidate its finite mean?

## Prospective protocol

Main is e9331e4. Two maximum finite float64 readings produce an infinite
mean through RelationalFeaturizer. With two positive maxima followed by two
negative maxima and 1e-300, the expected mean is 2e-301 and main returns
infinity. These development examples establish an arithmetic defect.
Preserve the ordinary summation path. If a sum becomes infinite, take only
its group's sorted range and recompute finite readings with an exact
accumulator before dividing. Keep the current handling of empty groups,
missing observations and true infinity. Freeze the fix before evaluation.

* Numeric stress. Use 8,192 owners with 12 events each at consecutive times
  and a strict cutoff at event 10 (the last two rows are invisible). Reserve
  seeds 81831 and 81832. Test ordinary uniform data, one extreme owner in
  64, and all extreme owners. Construct positive and negative same-sign
  runs (all totals overflow) and cancelling runs with a remaining small
  finite value. Check every visible mean against an independent Fraction
  oracle. Require exact results for every rescued group and bit-identical
  ordinary means between revisions. Test repeated and permuted queries,
  strict-cutoff equality and snapshots with physically deleted future rows.
* End-to-end ordinary controls. Reuse the existing wide relational
  classification worker (the two new seeds) and the MovieLens 100K
  regression worker on its existing origins 1 and 2, unwindowed base
  feature catalog. Keep splits, learner budget and metrics unchanged.
  Require identical feature/prediction hashes and task scores per pair.
  Report full feature construction, learner fit, prediction and sampled RSS.
* Run two fresh-process repetitions per case/seed/source in opposite order,
  pin to logical CPU 0, cap native threads at one. Flag a median paired
  slowdown above 15% for ordinary transform or the sum of feature, learner
  and prediction times on either end-to-end workload. Report fallback cost
  even if large. The target is a defined finite feature, not a quality lift.

## Decision

Keep the numerical correction. Over two reserved seeds, the baseline
returned infinity for all 16,640 affected group/case observations (128 mixed
and 8,192 extreme groups per seed, counting repetitions once). The candidate
matched the exact rational oracle in every affected group. Ordinary groups,
including ones sharing the same transform with overflowing groups, retained
their bytewise results. The public regression also exercises actual positive
and negative infinity, repeated owners, missing values, an empty group and
a finite 2e-301 residual after cancellation.

The fallback is expensive when it applies to most groups. With one owner in
64 affected, median transform time was 12.67 → 14.73 ms. With all owners
affected it was 13.25 → 143.99 ms. Those baseline times produced infinity.
The targeted change is appropriate for correctness. It is not evidence
of faster transforms or better predictive quality on ordinary data.

| Workload | Phase | Wall time (ms), main → candidate | Peak process RSS (MiB), main → candidate |
| --- | --- | ---: | ---: |
| ordinary | fit | 9.43 → 9.72 | 192.29 → 190.26 |
| ordinary | transform | 13.87 → 9.82 | 193.61 → 192.14 |
| mixed | fit | 10.43 → 10.09 | 192.21 → 190.49 |
| mixed | transform | 12.67 → 14.73 | 193.43 → 194.52 |
| extreme | fit | 10.23 → 10.41 | 192.67 → 192.98 |
| extreme | transform | 13.25 → 143.99 | 194.21 → 195.06 |
| wide | features | 73.75 → 72.40 | 237.73 → 239.49 |
| wide | learner | 122.37 → 119.33 | 241.50 → 243.24 |
| wide | predict | 31.68 → 31.95 | 241.52 → 243.25 |
| movielens | features | 169.46 → 173.39 | 234.68 → 234.60 |
| movielens | learner | 120.46 → 128.74 | 221.04 → 220.85 |
| movielens | predict | 21.26 → 20.35 | 221.05 → 220.86 |

Numbers above are medians across four runs per revision. In paired
comparisons, median transform time changed by −25.83% (range −30.20% to
−2.78%) for ordinary inputs, +27.57% (−2.26% to +37.74%) for mixed
inputs and +1,046.53% (+974.51% to +1,465.11%) for the saturation
stress. The ordinary fast path gains a check for infinite totals. We
interpret its timing difference as run variation. RSS is an absolute
process peak sampled every 5 ms, including data and initialized libraries.

Across the two wide classification seeds, average precision was 0.80331
and 0.81639 for both revisions. On MovieLens, RMSE was 1.04691 at origin
1998-02-15 and 1.04731 at origin 1998-03-01 for both. Train features,
held-out predictions and split digests were identical. Median paired
feature + learner + predict time changed by −1.55% (range −7.98% to
+4.48%) on wide classification and +1.43% (−8.88% to +26.05%) on
MovieLens. All three ordinary-time checks stayed inside the frozen 15%
median slowdown limit. MovieLens is one previously evaluated real dataset.
These controls do not establish a leaderboard result or the frequency of
overflow in production data.

## Reproduce

Use the locked benchmark environment and the checksum-verified MovieLens
100K archive from the [historical evaluation](../aggregation/movielens.md).
Use separate clean source checkouts of main at `e9331e4` and the candidate
at `c73e47b`. From the reporting checkout, pin the replay to one logical CPU:

```sh
python -m benchmarks.experiments.finite_mean.replay BASE CANDIDATE ML_100K_ZIP new-results.jsonl
python -m benchmarks.experiments.finite_mean.report new-results.jsonl
```

The [40 raw observations](./observations.jsonl) include both orders, revisions
or Git trees, paired splits, separate phase times and peak RSS. The last
MovieLens block ran from a clean worktree of the same candidate SHA after
the worker's clean-tree check detected an unstaged documentation edit.
The failed preflight produced no measurement. Workers ran on logical CPU 0
of an Intel Xeon Platinum 8573C in x86-64 Linux with Python 3.12.14, NumPy
2.5.5, pandas 3.1.1, LightGBM 4.7.0 and scikit-learn 1.9.1.
Other checks used different logical CPUs under a shared four-core quota.
The numerical worker excludes the Fraction oracle, visibility comparisons
and query-order checks from its fit/transform timers. The candidate
recovers groups whose total becomes infinite. Finite cancellation and
nonrepresentable sums for the separate `sum` primitive are outside scope.
