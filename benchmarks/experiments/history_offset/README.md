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

## Decision and held-out quality

**Reject the fixed half-residual correction for production.** On MovieLens
1M its average RMSE was 1.0080 stars, behind history alone at 1.0051. On
bikes it achieved 96.86 rentals per hour, behind direct fitting at 92.91.
On the 100K bridge, the candidate was 4.31% worse than the historical
forecast, exceeding the frozen per-origin tolerance. A different ablation
winning on an individual family does not change the decision.

The historical development replay used the original unaugmented MovieLens
100K script on the same 1,078 test rows and 8,269 training rows as before.
The historical predictor reproduced its archived RMSE of 1.08630 exactly.
Direct boosting on current main scored 1.21255 compared to the archived
1.23333. We reproduced the **direction** of the gap, not identical learned
predictions across intervening revisions. The reserved experiment below
uses eight preceding periods and adds the historical predictor as an input
to both learned models. It is a separate comparison.

| Dataset and origin | Train / test rows | History | Direct | Half direct + half history | Full residual correction | Half residual correction (primary) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ml100k 1998-03-29 | 8432 / 1267 | 1.1418 | 1.3024 | 1.2012 | 1.2764 | 1.1910 |
| ml1m 2000-10-01 | 22317 / 2483 | 0.9848 | 1.0090 | 0.9906 | 1.0194 | 0.9956 |
| ml1m 2000-12-01 | 22827 / 3220 | 1.0253 | 1.0275 | 1.0198 | 1.0286 | 1.0204 |
| bikes 2012-01-02 | 1339 / 167 | 66.1548 | 89.0559 | 69.9522 | 75.4602 | 65.7338 |
| bikes 2012-05-07 | 1341 / 168 | 159.2039 | 69.9249 | 97.2340 | 69.4200 | 94.4967 |
| bikes 2012-09-03 | 1343 / 168 | 175.3032 | 119.7415 | 129.7465 | 120.8369 | 130.3485 |

| Origin mean RMSE ± population SD | History | Direct | Half direct + half history | Full residual | Half residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| MovieLens 1M (stars) | 1.0051 ± 0.0202 | 1.0183 ± 0.0092 | 1.0052 ± 0.0146 | 1.0240 ± 0.0046 | 1.0080 ± 0.0124 |
| Bike Sharing (rentals/hour) | 133.55 ± 48.11 | 92.91 ± 20.52 | 98.98 ± 24.44 | 88.57 ± 22.95 | 96.86 ± 26.43 |

Full residual training outperformed direct training on average for bikes,
while performing worse on average for movie ratings. Shrinking that
correction helped on the ratings but removed some of its value on bikes.
These comparisons support neither a universal offset nor a universal
shrinkage strength. Unknown future reviewers, returning series and recorded
hours define these tasks. Their RMSE is not comparable to user-conditioned
recommender rankings or demand forecasts with observed weather.

## Resource costs

Median [minimum, maximum] over origins and both process orders. Feature
time includes building the database, fitting and transforming the training
queries and computing historical offsets. Learner time covers the single
100-tree fit. Prediction includes historical means, query transformation and
prediction. Raw data preparation and label/split assembly are outside the
timers. Full- and half-strength outputs share the same learned model and
prediction pass. The historical baseline requires no training phase. RSS is
absolute process memory, sampled every 5 ms and at phase boundaries.

| Dataset | Fit target | Features (ms) | Learner (ms) | Predict (ms) | Fit peak RSS (MiB) | Predict peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ml100k | history | — | — | 4.7 [4.1, 5.3] | — | 190.0 [189.8, 190.2] |
| ml100k | direct | 286.5 [249.1, 323.9] | 138.2 [123.8, 152.6] | 35.0 [34.0, 36.0] | 243.1 [242.8, 243.4] | 213.8 [213.6, 214.1] |
| ml100k | residual | 255.1 [250.3, 259.9] | 117.2 [115.2, 119.1] | 30.5 [30.0, 31.1] | 242.9 [242.4, 243.3] | 214.3 [213.8, 214.7] |
| ml1m | history | — | — | 15.8 [10.8, 19.9] | — | 223.8 [218.1, 229.6] |
| ml1m | direct | 1327.5 [852.4, 1737.2] | 206.3 [203.3, 245.5] | 181.4 [113.7, 249.2] | 546.4 [462.5, 629.9] | 387.5 [370.9, 403.6] |
| ml1m | residual | 1351.5 [839.7, 1837.4] | 222.3 [200.9, 267.7] | 175.9 [109.5, 229.0] | 545.9 [463.1, 629.4] | 387.1 [371.7, 403.1] |
| bikes | history | — | — | 3.2 [2.6, 4.2] | — | 185.1 [184.6, 186.1] |
| bikes | direct | 89.3 [71.6, 108.1] | 70.9 [65.3, 79.8] | 10.5 [8.9, 13.9] | 195.7 [194.8, 199.3] | 194.9 [194.4, 195.7] |
| bikes | residual | 85.5 [71.5, 101.7] | 70.3 [64.9, 140.0] | 10.7 [9.3, 34.5] | 195.8 [194.4, 197.1] | 194.7 [193.7, 196.0] |

## Causality and reproduction

All 36 observations matched their split digests, all learned arms used
identical training feature matrices per origin and both execution orders
produced identical predictions. Tested two probes at each of nine cutoffs
per origin on all six splits. Physical deletion of future history and
insertion of a sentinel at the cutoff preserved predictions' input features
and the independently calculated historical anchor. Moving the sentinel
just before the cutoff changed its owner's features and anchor; the other
owner's raw relational features were unchanged. The global shrinkage prior
intentionally shares observations already visible across owners. Each
learned predictor also returned the same first prediction alone as in batch.

No future labels were fed back within a test period. The recurring film and
hour-of-week keys match the returning-series use case. A training bike label
whose completion time equalled the evaluation cutoff was excluded. The
two movie archives represent related recommendation domains, while bike
rentals form an independent domain. Six periods do not establish a general
ranking, and timing repeats do not provide independent accuracy estimates.

Use the locked benchmarks environment and these unmodified public archives
in CACHE, verifying the checksums in the loaders:

- GroupLens [MovieLens 100K](https://files.grouplens.org/datasets/movielens/ml-100k.zip) as `ml-100k.zip` and
  [MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip) as `ml-1m.zip`.
- Fanaee-T, H. (2013), [UCI Bike Sharing](https://doi.org/10.24432/C5W894),
  [original archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip)
  as `uci-bike.zip`. Data are not redistributed here.

The protocol is commit 5e99ea0, and the measured implementation is 0cd6f5f.
The reporting revision replaces a deprecated pandas weekday alias with its
equivalent and reproduces bike split, matrix and prediction digests. Use one
CPU per worker. The replay sets OpenMP, OpenBLAS, MKL and NumExpr to one
thread in child processes. In this run timing workers used logical
CPU 0, audit workers CPU 2, on an Intel Xeon Platinum 8573C, Linux x86-64.
Python 3.12.14, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1, LightGBM 4.7.0 and psutil 7.2.2.

```sh
python -m benchmarks.experiments.history_offset.replay CACHE new-observations.jsonl
python -m benchmarks.experiments.history_offset.replay CACHE new-audits.jsonl --audit
python -m benchmarks.experiments.history_offset.report
```

The report verifies the archived [observations](observations.jsonl) against
the [cutoff audits](audits.jsonl). For the [development replay](development.jsonl),
run the existing [MovieLens worker](../aggregation/movielens.py) with
`ml-100k.zip 0 regression base` and then `ml-100k.zip 0 regression reference`.
