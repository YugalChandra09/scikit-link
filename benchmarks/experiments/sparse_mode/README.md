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
mode-only featurizer with three independent categorical columns. Fit it on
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
