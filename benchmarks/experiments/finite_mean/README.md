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
