# Can a tree split a numeric feature when all requested quantiles equal its minimum?

## Prospective protocol

Baseline is e2bbb078442999f4e70feaf700b849f6f13bdfea. With more distinct
values than bins, all weighted empirical quantiles can select the minimum.
Dropping that position leaves a varying numeric feature without any threshold.
Only when there are no valid positions, use the gap between the first two
distinct training values. Preserve all existing nonempty candidate sets.
Use a single fixed change, with no tuning on evaluation scores.

Use seeds 78011, 78012 and 78013, a 75/25 entity-disjoint split, a fixed tree
seed of 19 and a single CPU. Run paired fresh processes twice in reverse
orders. Use depth four across workloads. Record fit and prediction wall time
and peak process RSS separately. Check the first prediction alone and reserve
all test rows from fitting, bin construction and design. On ordinary tabular
tasks include an exact sklearn decision tree at the same depth.

- Rare continuous activity: 160,000 entities, 0.3% have distinct positive
  readings, the rest zero. Predict activity with default 255 bins. Repeat on
  the identical feature with independently permuted labels (negative control).
  Score average precision. The clean task isolates a mechanism, not a realistic
  performance estimate. Require perfect AP on all three clean splits.
- Relational regression: 3,000 owners, one numeric measurement per owner,
  12% active with distinct positive values, noisy continuous outcome shifted
  for active owners. Four bins stress a constrained histogram. Use only a
  visible child measurement and a future conflicting measurement exactly at
  cutoff. Compare solo predictions after deleting excluded rows. Score RMSE.
  Require better mean RMSE and exact cutoff/solo controls.
- Unmodified sklearn digits classification and diabetes regression: default
  bins and four bins each. Score macro F1 and RMSE. Retain both as external
  distribution controls. Require identical default-bin predictions on these
  cases and report every difference at four bins.
- Replay published PKDD99 loan-default forest seed 0/fold 0 using the existing
  forest_prediction/references.py tool, stored hyperparameters and splits.
  Require identical predictions on this compatibility check.

Reject the change if a public weighted-vs-repeated-rows regression or a
pre-existing tree contract fails. Report timing dispersion, absolute peak
memory, paired comparisons and all reference scores. Do not change the gates,
feature representation or defaults after scoring.

## Held-out results

The frozen change (711c9e2) restores the split on every positive-signal
stress case. On the permuted-label control, average precision stays near
the 0.003 prevalence. Of the real datasets, digits with four bins changes
on just one split, with macro F1 increasing from 0.618513 to 0.623375 on
seed 78011. The default-bin results on both real tabular tasks are identical.
The strong gains below are from deliberately constructed datasets.

Scores are mean ± population SD over three reserved splits. The reference
is an exact scikit-learn decision tree of depth four on the same inputs and
split. The last column counts seeds with byte-identical baseline and
candidate predictions.

| Case | Baseline | Candidate | sklearn reference | Identical |
| --- | ---: | ---: | ---: | ---: |
| rare | 0.003 ± 0 | 1 ± 0 | 1 ± 0 | 0/3 |
| permuted | 0.003 ± 0 | 0.00300599 ± 4.24e-06 | 0.00300913 ± 2.49e-07 | 0/3 |
| temporal | 0.998352 ± 0.0245 | 0.29271 ± 0.00588 | — | 0/3 |
| digits255 | 0.528239 ± 0.00932 | 0.528239 ± 0.00932 | 0.529258 ± 0.0107 | 3/3 |
| digits4 | 0.617182 ± 0.0262 | 0.618803 ± 0.0263 | 0.529258 ± 0.0107 | 2/3 |
| diabetes255 | 64.811 ± 2.38 | 64.811 ± 2.38 | 65.2218 ± 1.43 | 3/3 |
| diabetes4 | 62.2771 ± 2.99 | 62.2771 ± 2.99 | 65.2218 ± 1.43 | 3/3 |

The published PKDD99 loan-default forest on seed 0, fold 0 scored ROC AUC
0.912568306 on both revisions (137 loans), with identical prediction digest
`8fef4bec910695e23890583d5849edc88ab9d8adc7a3f3c25331c02424fee532`.
On this same fold, the repository records 0.960656 for manual features with
LightGBM and 0.989617 for the relational featurizer with LightGBM. Those
reference models were not retrained here. The published protocol treats
undated order and disposition rows as visible at every cutoff; the separate
temporal experiment explicitly deletes cutoff-equal rows and refits.

## Time and memory

Baseline → candidate values are medians over six fresh processes per version.
The last columns show median paired relative changes and their full ranges.
Fit includes feature construction and tree building. Peak RSS uses the
harness's 5 ms sampling plus entry and exit; short transients can be missed.

| Case | Fit (ms) | Predict (ms) | Fit RSS (MiB) | Predict RSS (MiB) | Paired fit | Paired predict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rare | 68.33 → 84.48 | 1.78 → 2.93 | 215.75 → 217.81 | 198.29 → 200.14 | +38.0% [+3.0, +693.5] | +71.1% [+49.6, +621.9] |
| permuted | 87.34 → 131.41 | 1.82 → 3.18 | 217.56 → 222.55 | 198.46 → 200.48 | +29.6% [-3.1, +121.3] | +75.7% [+48.6, +213.4] |
| temporal | 9.77 → 11.16 | 1.01 → 1.94 | 192.38 → 192.27 | 192.41 → 192.30 | +13.1% [-3.2, +23.6] | +94.6% [+74.4, +115.8] |
| digits255 | 59.40 → 56.73 | 8.16 → 8.12 | 200.36 → 200.44 | 199.81 → 200.03 | -3.5% [-34.9, +40.4] | -0.2% [-7.2, +13.5] |
| digits4 | 68.82 → 71.87 | 7.91 → 8.50 | 200.58 → 200.13 | 199.05 → 198.67 | +9.2% [-2.4, +298.5] | +8.6% [-1.0, +1335.7] |
| diabetes255 | 27.81 → 22.81 | 1.99 → 1.91 | 193.20 → 193.30 | 193.26 → 193.30 | -21.7% [-84.2, -0.1] | -3.9% [-83.8, +21.3] |
| diabetes4 | 23.98 → 22.59 | 2.09 → 1.89 | 192.51 → 192.63 | 192.54 → 192.63 | -2.5% [-12.1, +39.3] | -9.3% [-15.9, +6.1] |

Recovering a split costs time compared with predicting from a single leaf.
On rare activity the median batch of 40,000 predictions costs 1.15 ms more.
The timings on this shared machine have wide ranges, including a 14-fold
paired prediction ratio on digits at four bins. They do not establish a
speedup. Byte-identical predictions on a given split are stronger evidence
of compatibility than a similar mean score.

## Timing replay after local validation finished

Because the primary timing ratios varied widely, repeat all 84 observations
after the local test and site-build workloads finished. This supplementary
run compares e2bbb07 with 946cefa, which adds docstrings and reporting to the
same frozen algorithm. CPU affinity, thread counts, scripts, splits and
settings match the primary run. Every score, prediction digest and reference
score matched its original observation. Both runs are retained separately.

| Case | Fit (ms) | Predict (ms) | Fit RSS (MiB) | Predict RSS (MiB) | Paired fit | Paired predict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rare | 86.36 → 104.67 | 1.85 → 3.18 | 217.37 → 217.72 | 198.52 → 199.93 | +21.2% [-41.4, +87.4] | +63.7% [-18.7, +127.9] |
| permuted | 84.52 → 127.58 | 1.84 → 3.11 | 217.83 → 222.48 | 198.49 → 200.68 | +64.8% [-1.5, +165.1] | +65.3% [+57.8, +81.6] |
| temporal | 9.76 → 11.79 | 1.08 → 1.93 | 192.33 → 192.42 | 192.33 → 192.42 | +22.7% [+4.5, +126.5] | +79.7% [+66.8, +103.6] |
| digits255 | 64.58 → 68.75 | 8.07 → 8.01 | 200.73 → 200.85 | 200.11 → 200.32 | +1.4% [-41.4, +36.8] | -3.3% [-29.5, +6.2] |
| digits4 | 64.05 → 60.71 | 7.95 → 8.26 | 200.91 → 200.20 | 198.72 → 198.85 | -10.4% [-22.1, +26.0] | +1.6% [-8.3, +38.5] |
| diabetes255 | 26.41 → 25.48 | 2.05 → 1.97 | 193.01 → 193.33 | 193.07 → 193.39 | +0.8% [-57.3, +19.6] | -5.3% [-70.9, +9.1] |
| diabetes4 | 25.29 → 22.89 | 2.13 → 1.95 | 192.73 → 192.65 | 192.73 → 192.68 | -8.7% [-59.1, +44.1] | -6.7% [-67.7, -2.1] |

On rare activity the batch prediction time rose again, from 1.85 to 3.18 ms.
The earlier 14-fold timing ratio on digits at four bins did not recur; the
largest paired prediction increase in the replay was 38.5%. Millisecond-scale
timings still varied substantially. See [every replay observation](./timing-replay.jsonl).

## Reproduce

Use the locked benchmark environment, a checkout at e2bbb07 and one at
711c9e2. Use the replay and observation scripts from this experiment's
directory on the reporting revision. The worker selects the requested source
tree through PYTHONPATH. Pin the launcher to one available CPU. For example,
on Linux with CPU 0 available, run from the reporting checkout:

```shell
taskset -c 0 python -m benchmarks.experiments.skewed_bins.replay BASE_CHECKOUT CANDIDATE_CHECKOUT new-results.jsonl
```

For PKDD99 run the existing
[forest reference replay](../forest_prediction/references.py) with
`--pkdd-cache CACHE_DIR` once under each source revision. All 84 primary
observations are in [observations.jsonl](./observations.jsonl). Repeated
processes had identical predictions on the same split. The temporal
counterfactual and solo-query checks passed on every run.

Measurements used an Intel Xeon Platinum 8573C cloud host, x86-64 Linux,
Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1 and psutil
7.2.2. The primary runs used NumPy tree kernels and one thread for BLAS and
OpenMP. Other validation processes used separate CPU affinity on the same
machine and shared its four-core quota.

## Additional reserved PKDD99 folds

Before measuring further real relational outcomes, freeze e2bbb07 and
6b8b389. Use seed 0 from the published split manifest and take folds 1 and 2
in sequence after the fold 0 replay. Fit both variants with 16 trees, depth
four, seed 19, no learned conditions, 255 bins and one thread. Use the same
train and test rows in each pair. Compare ROC AUC, average precision, fit and
prediction time and peak RSS in two reversed-order fresh-process repetitions
per fold on CPU 0. Check disjoint accounts, exclusion of the loan outcome
table, and prediction equivalence for a test row alone and batched. Preserve
all observations and compare to the previously published tuned references
on the same folds. These retrospective folds are public and have appeared
in the benchmark; their results did not select the change or these settings.

All eight runs matched on per-account probabilities within each fold, as well
as on AP and ROC AUC. These two folds and fold 0 cover distinct held-out
accounts. Timing and sampled peak RSS below are the medians of two runs per
revision, baseline → candidate. Positive/test counts show class imbalance.

| Fold | Positive/test | ROC AUC, both | AP, both | Fit (s) | Predict (ms) | Fit RSS (MiB) | Predict RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16/137 | 0.79416 | 0.55802 | 0.20 → 0.19 | 12.28 → 12.80 | 506.94 → 510.54 | 506.95 → 510.55 |
| 2 | 15/136 | 0.93774 | 0.71936 | 0.23 → 0.18 | 13.75 → 11.47 | 511.71 → 508.42 | 511.72 → 508.11 |

The published tuned relational forest achieved 0.82748 and 0.88485 ROC AUC
on these folds. Manual features with LightGBM reached 0.92200 and 0.97906,
and the relational featurizer with LightGBM reached 0.93595 and 0.95647.
Only baseline versus candidate uses the identical 16-tree budget. The older
tuned scores supply context; the reference models were not retrained in
this replay. The PKDD99 task's treatment of undated tables and its random
account folds prevent an interpretation as a prospective deployment test.

Run `python benchmarks/experiments/skewed_bins/pkdd.py CACHE_DIR INDEX`
with INDEX 1 or 2. Set PYTHONPATH to each target checkout's src and the
reporting checkout, as in the primary replay. Pin all runs to the same CPU
and alternate the two variant orders across two repetitions per fold.
[Raw timings, RSS and split/prediction digests](./pkdd.jsonl).
