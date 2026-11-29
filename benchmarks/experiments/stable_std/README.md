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
