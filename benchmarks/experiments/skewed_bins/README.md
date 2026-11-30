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
