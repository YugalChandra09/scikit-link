# Does interquartile range improve relational predictions?

## Protocol recorded before measuring outcomes

Baseline is main at 9664a213d2e430c6486c61b341fd10e1b766ef75. Use the public
RelationalFeaturizer with count, mean, standard deviation, median, minimum and
maximum. Add only per-group interquartile range (IQR, linear Q75 − Q25).
The numeric candidate is a benchmark-local primitive. Count only visible,
nonmissing measurements for the quartiles. A singleton has IQR zero and an
empty group has a missing value. Hypothesis: a robust measure of spread helps
when the label depends on ordinary variation but extreme, uninformative
observations inflate the standard deviation.

Freeze all variants before reading test scores. Use one-thread CPU LightGBM
with 100 trees, default learning rate, no tuning or early stopping. Run two
counterbalanced fresh-process repetitions on each real dataset. Repetitions
measure timing dispersion on the same held-out data. Pin workers to one CPU
and report absolute RSS, train feature, learner and full prediction time.
Evaluate both candidates with the same model seed (0), target, split,
feature visibility, hardware and package versions.

* Smartphone HAR (UCI 240): predict six activities from the nine published
  inertial-signal channels in each 128-reading window. Preserve the publisher's
  train/test split by subject and assert zero subject overlap. Never pass subject
  ID or window ID to the learner. Score macro F1. Compare with the same learner
  on the publisher's 561 engineered time/frequency features.
* Household power (UCI 235): predict the *next calendar day's mean active
  power* from the preceding complete day's seven measurement channels. Require
  at least 90% coverage of the active-power minutes in both days. Do not
  impute outcomes or bridge calendar gaps. Train on forecast labels ending by
  2010-01-01, evaluate on feature days starting on or after that date. Use the
  forecast origin (midnight following the feature day) as a strict cutoff.
  Score RMSE in kW and compare with persistence (feature-day mean).
* Synthetic stress and negative control: regression on latent log-scale in
  3,000 independent entities with 24 numeric observations per entity. For the
  stress condition replace 10% of observations by independent large outliers.
  The clean condition uses the same entities and latent scale without outliers.
  Reserve generator seeds 3101, 3102 and 3103, train/test split 75/25 by
  entity with seed 601. Use the same budget and report RMSE. These constructed
  tasks test the mechanism and cannot independently establish real-world value.

Proceed with a library primitive only if at least one real task improves by
at least 1% relative on its metric and the other loses at most 1%, synthetic
contaminated RMSE improves by at least 5% on average and mean clean RMSE
worsens by at most 2%. Check finiteness, participant and temporal boundaries,
group isolation and cutoff equality against physical deletion and an
independent NumPy oracle. Keep all costs and negative results. These thresholds
are an engineering decision, not significance tests. This study cannot
establish a leaderboard ranking or improvements in search CTR.

Source archive SHA-256 values are
`c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`
for [Anguita et al., smartphone HAR](https://doi.org/10.24432/C54S4K) and
`9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`
for [Hébrail and Bérard, household power](https://doi.org/10.24432/C58K54).

## Decision

**Reject promotion of IQR to a library primitive in this experiment.** The
constructed contamination case improved substantially, but the HAR increase
fell below the 1% threshold and power RMSE regressed more than the permitted
1%. None of the held-out results were used to retune the feature, learner,
split or acceptance rule. The implementation remains scoped to this benchmark.

| Task and metric | Baseline | With IQR | Task-specific reference |
| --- | ---: | ---: | ---: |
| HAR, macro F1 ↑ | 0.8349 | 0.8361 | 0.9313, published 561 features |
| Daily power, RMSE in kW ↓ | 0.2643 | 0.2730 | 0.2916, previous day's mean |
| Contaminated scale, RMSE ↓ | 0.6188 ± 0.0286 | 0.2931 ± 0.0097 | |
| Clean scale, RMSE ↓ | 0.2313 ± 0.0066 | 0.2317 ± 0.0065 | |

The baseline already includes count, mean, sample standard deviation, median,
minimum and maximum. Both models also share all available dates and model
settings. Relative to that baseline, IQR improved pooled HAR macro F1 by
0.146% and hurt power RMSE by 3.311%. It improved individual macro F1 for
three of nine held-out people and RMSE for five of eleven calendar-month
blocks. These subgroup counts are descriptive. The synthetic scores give
mean ± population SD over three generator seeds. On each fixed real split
the two repetitions produced the same predictions, so they provide timing
replicates only.

HAR uses 7,352 training and 2,947 test windows. The engineered reference
includes time- and frequency-domain features from the publisher. Its timings
exclude the publisher's offline feature generation. The household task uses
1,100 training and 309 test days after coverage and calendar-gap checks. It
represents one household. Neither experiment supports a leaderboard claim.

| Task | Variant | Features (s) | Learner (s) | Fit (s) | Predict (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HAR | Baseline | 1.978 ± 0.001 | 2.312 ± 0.095 | 4.289 ± 0.096 | 0.774 ± 0.003 | 736.9 ± 0.0 |
| HAR | With IQR | 3.551 ± 0.012 | 2.536 ± 0.026 | 6.088 ± 0.013 | 1.332 ± 0.006 | 735.7 ± 0.6 |
| Daily power | Baseline | 1.576 ± 0.286 | 0.147 ± 0.033 | 1.723 ± 0.319 | 0.393 ± 0.056 | 893.3 ± 0.3 |
| Daily power | With IQR | 2.040 ± 0.009 | 0.130 ± 0.003 | 2.170 ± 0.006 | 0.559 ± 0.009 | 892.8 ± 0.3 |

Timing is mean ± population SD over two fresh processes per real variant.
Absolute RSS is the largest sampled phase peak per process, including
resident input data. Fit sums feature construction and learner fit.
Preparation, disk loading, database handle creation and raw signal acquisition
precede the timers. The suite ran on one pinned Xeon Platinum 8573C core in
the cloud, using the Python 3.12 environment and lockfile documented in the
[aggregation experiment](../aggregation/README.md#reproduce).
Other jobs used different CPU cores on this machine.

## Reproduce the 36 observations

Start from the project root with the locked benchmark dependencies installed.
Download the original archives into a directory outside the repository
and keep their names as below. The preparation command validates both hashes.
The runner checks a public featurizer oracle before measurements. It includes
a repeated query, empty group, missing value, one-value group, quartile
interpolation, foreign group, and events at and after cutoff.

```sh
curl -fLsS 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip' -o ../uci-har.zip
curl -fLsS 'https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip' -o ../uci-power.zip
uv run --no-sync python -m benchmarks.experiments.robust_dispersion.prepare .. ../robust-inputs
taskset -c 1 uv run --no-sync python -m benchmarks.experiments.robust_dispersion.replay ../robust-inputs ../robust-results.jsonl
```

The recorded baseline revision is `9664a21`, the prospective protocol is
`22543b1` and the evaluated experiment code is `b376c17`. Use a free CPU
available on your machine in place of CPU 1. [All observations](observations.jsonl)
include per-block scores, phase-specific RSS, split and target hashes, and
prediction hashes. Published inputs and individual records remain external.
