# Can boosting improve on a causal historical mean by fitting its residual?

## Prospective decision

Freeze main e9331e4 and an experiment-only regression rule before scoring.
At each forecast origin, let h be the mean of the series' earlier observations,
shrunk to the earlier global mean with ten pseudo-observations (the existing
MovieLens reference). Train one regressor on y − h. The primary candidate
predicts h + 0.5 f(X, h). The fixed half correction conservatively shrinks
uncertain learned adjustments. Compare with h alone and a regressor trained
on y given exactly the same X and h. Also score h + f(X, h) and the average
of h with the direct prediction to distinguish residual training from simply
averaging forecasts. Never select an ablation on test scores.

First reproduce the already-published 1998-02-01 MovieLens 100K regression
gap with the original runner. This is a development check only. Reserve the
following tasks, with all choices shared across tasks unless defining a
forecasting problem requires a different calendar or entity.

- MovieLens 100K bridge: 1998-03-29, the next complete 14-day origin after
  the old evaluations. Keep the original film task, conditional on another
  rating. Train on the preceding eight nonoverlapping 14-day origins.
- MovieLens 1M replication: 2000-10-01 and 2000-12-01. Predict the first
  rating of each previously rated film in the following 14 days, breaking
  timestamp ties by ascending user ID. Train over eight preceding 14-day
  origins. The learner receives neither film nor reviewer ID.
- UCI Bike Sharing: at Monday midnight forecast hourly rental totals for the
  following week, conditional on the hour being recorded. Group historical
  counts by hour of week; only hourly counts completed strictly before
  forecast origin are visible. Use Monday 2012-01-02, 2012-05-07, 2012-09-03.
  Train over the preceding eight nonoverlapping weeks. Include known calendar
  hour, weekday, month and holiday status. Exclude observed weather and the
  registered/casual counts that sum to the target.

Use the public RelationalFeaturizer's default history catalog, without raw
keys, and LightGBM squared-error regression, 100 trees, seed 0, one thread,
no search or early stopping. Fit once per origin. Two fresh-process repeats
with reversed method order measure timing. Report RMSE on original units,
equal-weight origin mean and spread per dataset, train feature and learner
wall time, end-to-end prediction time, and sampled absolute peak RSS. The
history-only reference may skip model training. Every competing method sees
the same past history and rows. Never feed held-out target observations back
into features within their forecast horizon.

Consider production promotion only if the primary candidate improves mean
RMSE at least 1% against **both** direct and history on **each** of MovieLens
1M and bikes and loses at most 3% against the stronger comparator on every
reserved origin (including the 100K bridge). Require identical split digests,
causal snapshot checks, and deterministic predictions across timing repeats.
Otherwise keep the tested intervention as a benchmark result. The fixed
rule is a practical decision threshold, not a statistical significance test.
