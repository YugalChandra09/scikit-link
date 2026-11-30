# Does chronological calibration improve a forecast from relational boosting and history?

## Frozen protocol

Use main at `0bdf8dd62903ee2838ea153379ac4c8ae3d9e4ea`. The MovieLens gap motivates this question. The previous residual experiment (#19) fitted residuals with a fixed half correction. Here the base learner fits the target directly, and an earlier rolling forecast estimates how much of its prediction to use. Keep the package API and all defaults intact throughout evaluation.

Reserve two previously unused families: [ETTh1](https://github.com/zhouhaoyi/ETDataset) transformer oil temperature and [UCI Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume). Use hourly recorded values only and average duplicate timestamps within the published local clock. Treat a value as available one hour after its timestamp. This is a retrospective availability assumption. Never use realized weather or load as a future covariate. Score the latest Monday-starting week fully within each archive's timestamp extent and the week five weeks before it. Score observed hours only. Require at least 84 observed target hours in each calibration and evaluation week. No substitution of windows.

At each outer origin use a fixed beginning of history 28 weeks before it. An entity is an hour of the week. Every row in one forecast week has the same Monday cutoff. For each slot compute its strictly prior mean shrunk to the strictly prior pooled mean with ten pseudo-observations (h). Also compute the latest value for that slot (seasonal naive) and the latest pooled observation (persistence). Both learners see the same historical records, direct baselines and known calendar fields. Use public native RelationalGradientBoostingRegressor and a public RelationalFeaturizer plus LightGBM. Provide mean, count, min, max and last on the history path; disable learned filters. Each fit uses the eight preceding weekly label periods, restricted to labels already available at its origin. Earlier targets can legitimately enter later training weeks as observations.

For each learner calibrate the number of stages among 8, 16 and 32 on the three weeks immediately before the outer origin, each with an eight-week rolling training set. Each calibration fold fits once to 32 stages (depth 2, rate 0.1, seed 17, one CPU thread). Select the fewest stages minimizing pooled calibration squared error. Fit the final model on the eight preceding weeks with that stage count. Native direct d and the candidate use the same four fits. Learn one scalar from the native model's chronological validation predictions. For z = d − h, set alpha = clip(sum(z*(y−h)) / (sum(z*z)*(1+168/n)), 0, 1), or zero if the denominator is zero. The penalty shrinks by one week of observations in a scale-independent way. Forecast h + alpha*(d−h). Compare the native direct, fixed midpoint, unregularized blend (penalty zero), historical mean, both naive forecasts and separately calibrated LightGBM. No selection across methods on held-out scores.

Promote only if the regularized blend reduces mean origin RMSE by at least 1% against each of native direct, calibrated LightGBM and h separately in **both** families, with no origin losing more than 3% against its strongest prespecified comparator (including the naive forecasts). Require identical splits, causal checks and deterministic predictions on two fresh-process repeats in reversed execution order. Require median total fit and predict time no more than 1.25 times the equally calibrated native direct, and peak RSS no more than 1.15 times native direct in each family. Measure phases using wall clock and sampled process RSS. No changes after unblinding. Preserve a negative as a benchmark only.

For every scored origin physically remove readings whose availability is at or after the forecast cutoff and verify both historical features and the fitted learners' predictions against that snapshot. Check the calibration and training input cutoffs too. Refit on an outer snapshot as an independent audit. Treat benchmark families as the units of generalization; overlapping weekly histories and timing repeats are not independent quality observations.

## Result

**Keep the combination as a benchmark.** Lower RMSE is better. Each family summary is the unweighted mean of its two origin RMSEs. The calibrated blend improved that mean over native boosting and LightGBM on ETTh1, and worsened it against both on Metro. Even on ETTh1 the persistence baseline had a lower mean RMSE (3.064) than the blend (3.315). Neither the datasets nor these four weeks establish a leaderboard result.

| Forecast origin | Hours | Historical mean | Latest in slot | Persistence | Native | LightGBM | Fixed midpoint | Unregularized blend | Regularized blend | Native weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 2018-05-14 | 168 | 7.133 | 5.454 | **3.793** | 4.290 | 4.239 | 5.321 | 4.290 | 4.339 | 0.950 |
| ETTh1 2018-06-18 | 168 | 2.425 | 3.258 | 2.334 | 3.000 | 3.030 | **1.728** | 3.000 | 2.291 | 0.780 |
| Metro 2018-08-20 | 167 | 578.41 | 299.13 | 2452.75 | **282.18** | 283.97 | 408.88 | **282.18** | 303.26 | 0.891 |
| Metro 2018-09-24 | 168 | 605.58 | 332.49 | 2649.93 | **300.83** | 303.68 | 423.65 | 304.05 | 354.85 | 0.732 |

On ETTh1, blending changed mean RMSE by −9.05% versus native, −8.80% versus LightGBM and −30.64% versus the historical mean. On Metro those changes were **+12.88%, +11.99% and −44.42%**. The weakest result relative to each origin's best reference exceeded the 3% guard in both families. All stage searches selected 32 trees. The historical mean was weak on Metro, and both the lower unregularized error and the fixed midpoint's larger error show the cost of pulling forecasts toward it in these two weeks.

## Time and memory

Medians and [min, max] across two origins and two fresh-process repeats per family. Fit includes historical calibration and final training. Prediction includes formation of all 168 weekly queries. For the blend the timed prediction also computes the two ablations and the direct prediction from the same model. RSS is the larger absolute process peak sampled during fit or predict, every 5 ms. Archive loading and label alignment for scoring were outside the timed phases. The history-only row includes no model fit. Short prediction times have limited sampling resolution.

| Family / forecast | Fit s | Predict s | Peak RSS MiB |
| --- | ---: | ---: | ---: |
| ETTh1 history | — | 0.004 [0.004, 0.004] | 197.29 [196.97, 197.62] |
| ETTh1 native | 0.617 [0.611, 0.621] | 0.007 [0.006, 0.007] | 203.13 [202.84, 203.30] |
| ETTh1 LightGBM | 0.226 [0.219, 0.228] | 0.006 [0.006, 0.021] | 205.68 [205.04, 206.41] |
| ETTh1 blend | 0.625 [0.620, 0.644] | 0.007 [0.006, 0.007] | 202.98 [202.76, 203.62] |
| Metro history | — | 0.004 [0.003, 0.004] | 201.50 [201.09, 201.82] |
| Metro native | 0.640 [0.598, 0.810] | 0.007 [0.006, 0.007] | 205.43 [204.76, 205.55] |
| Metro LightGBM | 0.238 [0.224, 0.244] | 0.005 [0.005, 0.006] | 207.57 [206.98, 207.95] |
| Metro blend | 0.639 [0.634, 0.643] | 0.007 [0.006, 0.009] | 204.90 [204.56, 205.29] |

Combined fit and prediction median time ratios to native were 1.013 and 0.999, with peak RSS ratios of 0.999 and 0.997. The quality thresholds determined the decision.

## Availability and reproducibility

All forecast-period labels were kept out of fit. Every method predicted all hours before scoring the observed labels. The audit removed records with availability at or after each of the twelve query cutoffs per origin. The historical input columns and public relational features matched the truncated snapshots exactly. At the four outer cutoffs this removed 169, 169, 168 and 169 records respectively, including one exactly at each cutoff. Both rebinding the fitted learners and completely refitting their calibration and final models yielded exactly the original predictions. All methods had matching held-out label and row digests, and both fresh-process repeats had identical predictions. Checks concern the specified retrospective availability convention. The archives do not verify when a production feed actually delivered or revised a measurement.

Reproduce from this checkout using the locked benchmark dependencies. Save the original input files in a local cache directory:

- [ETTh1 CSV at the source revision](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv) as `etth1-audit.csv`.
- [UCI Metro archive](https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip) as `metro-audit.zip`.

The worker verifies file SHA-256 before use. Run with the same CPU affinity across processes. The report reads the committed [observations](./observations.jsonl) and checks the gates. To check a replay, point the report at its output.

```sh
python -m benchmarks.experiments.causal_history_blend.replay --cache /path/to/data --out replay.jsonl
python -m benchmarks.experiments.causal_history_blend.report
python -m benchmarks.experiments.causal_history_blend.report replay.jsonl
```

Measured harness `2af34af`, preregistration `7765009`. Linux cloud CPU, Intel Xeon Platinum 8573C, pinned to one logical CPU, one thread and NumPy tree kernels. Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0 and psutil 7.2.2.
