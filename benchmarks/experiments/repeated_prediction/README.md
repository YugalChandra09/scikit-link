# Can a temporal prediction validate its population frame once?

## Prospective protocol

Baseline e9331e4. In a development profile of 40 public forest predictions
on 400 held-out customers (generator seed 439, 16 trees, depth 4), the warm
Numba path spent 68 ms validating X, 14 ms resolving entity/cutoff groups,
27 ms evaluating cached relational expressions and 51 ms computing forest
outputs (178 ms overall, profiled). Warm predictions made no calls to the
path walk or aggregate kernel. With the cache disabled, NumPy took 29 ms
walking paths and 108 ms aggregating in 40 predictions. The validation
reader independently wrapped the same native DataFrame twice with Narwhals.
Use the frame created for its names and shape to read its columns through the
existing column converter. Add no persistent state. Freeze this change before
scoring and retain the result if the rule below rejects it.

Use public predictions on the existing child/order temporal regression
generator (1,800 entities, 400 held out, independent seeds 78401 and 78402)
and real PKDD99 loan default (published folds 1 and 2, entity-disjoint
and target table excluded). Train 16 trees of depth four, one worker,
max_conditions=0 and random state 19 on each side. Pin one CPU and one
BLAS/OpenMP thread, use warmed Numba for fitting and prediction. Measure
each workload in four fresh-process pairs, two orders per seed/fold. Include
the full held-out batch and a singleton, with the default and disabled
expression cache. Time 60 public predictions per condition after two warmups.
Measure absolute process peak RSS and post-call RSS. Inspect released query
objects and the change in resident memory between calls 10 and 60. The
timing repetitions use fixed inputs and provide no extra quality samples.

Advance only if median paired warm-cache full-batch prediction latency falls
at least 5% on **both** schemas, median paired latency in each singleton or
cache-off control rises at most 10%, and peak RSS rises at most 4 MiB
(median per condition). Require exact predictions, leaf IDs and scores on
every pair and no retained query frame. Verify singleton/batch parity and
snapshot isolation with a changed event before the cutoff, an event exactly
at the cutoff and one after it. Do not retune on these splits. Fit time,
RMSE for the generator, ROC AUC and AP for PKDD99 are contextual measures.
