# Forest fit dispatch

## Protocol frozen before the comparison

Baseline is main at `4386a2a5ae325d08c0e0a461155be991a0712910`. Issue #7 identifies two dense arrays per tree prepared before growth. Change only when those arrays are prepared. Keep group size, tree growth, seeds and joblib backend unchanged. No estimator tuning.

- Stress public relational classifier fit on 8,192 synthetic entities with one numeric measurement each, depth one, 50 and 500 trees, one worker. Measure peak traced allocations during fit separately from latency. Require at least 30% lower median traced peak at 500 trees and a lower median process peak RSS. Compare peak growth from 50 to 500 trees.
- Reserved families are scikit-learn digits (stratified 75/25 split, balanced subsample classifier) and UCI Bike Sharing (predict daily total from previously completed days, chronological last quarter held out, regressor). Use 32 trees of depth two, one worker. Pair three seeds 4169, 7523 and 8931 in fresh processes. Alternate revision order by seed. Emit fit and prediction time, sampled RSS and score. Require exact prediction, tree text and bootstrap-index digests, and no median paired fit regression over 15% in either family.
- Exercise the cross-product of one/two workers, bootstrap on/off and plain/balanced-subsample classification on a small weighted data set with zero-weight rows. Check seed order, probability, tree text and row draws against main, plus existing forest tests including callbacks, out-of-bag estimates and the multiprocessing fallback. Reject on any compatibility failure.
- Limit math-library threads to one. Use one machine and the same CPU affinity for both revisions. Record raw observations and versions. These checks concern fit memory and exact parity under the specified workloads. OOB mask storage, parallel worker RSS, model quality improvements and leaderboard results are outside the memory claim.

### Timing diagnostic specified after the original gate failed

The original Bike median paired fit change was +23.1%. Keep that decision.
Replay Bike only at the same two code revisions, seeds, split, options and CPU affinity. Run four fresh pairs per seed, two baseline-first and two candidate-first, alternating order within each seed. Report every result and the median paired change by seed. This diagnostic cannot qualify the candidate for production.
