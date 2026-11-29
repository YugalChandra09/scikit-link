# Relational aggregation experiments

## Protocol fixed before evaluation

The reference revision is aa3109eb23cee09ff7a2df4bc78cd36e10bb7590.
Use Python 3.12 and the same uv.lock for both checkouts. Use the project benchmark
CLI with LightGBM, one thread, defaults only (zero trials), its inner early
stopping and train-only final fits. Run seeds 0 and 1, five folds for PKDD'99
and the official split for each of rel-f1 driver-top3, driver-dnf and
driver-position. Use manual LightGBM on PKDD and entity-only LightGBM on F1.
Do not merge these runs with the published tuned scores. The real tasks are
reserved for the final comparison. Do not use outer scores to design changes.

The development profile uses synthetic classification (seed 17, 3,500 entities,
12–32 orders, five noise child columns, 3% missing values, depth three).
Measure catalog fit and transformation, learner fit and end-to-end prediction
separately on independent generated populations, in fresh processes. Compare
predictions as well as metrics, since equal scores alone can hide changed
predictions. For the quality experiment, test one additional 90-day history
window across temporal tasks under the same learner budget. A fixed window
can expose recent changes or add sampling noise in sparse histories. Keep it
opt-in. No model or parameter is chosen from the held-out scores.

Also check first and last event ordering when valid timestamps differ by one
nanosecond. At modern dates these times coincide after conversion to float64
Unix seconds. Compare exactness through the estimator on held-out entities
and retain the smallest-value tie break for genuinely identical timestamps.
