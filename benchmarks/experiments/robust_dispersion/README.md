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
