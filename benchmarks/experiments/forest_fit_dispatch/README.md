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

## Results

**Keep the current dispatch implementation.** Preparing weights per group
reduced the 500-tree traced peak by 76.0% and the absolute fit RSS by
59.95 MiB. The original paired Bike fit times exceeded the 15% regression
threshold. The median of the per-pair changes differs from the ratio of the
two medians. This study measures an allocation saving, with inconclusive
latency at small fit times.

Each cell below is the median [minimum, maximum] over three seeds. RSS is
absolute process RSS in MiB, sampled every 5 ms. The traced peak comes from
a separate run, with tracing restricted to fit.

| Relational stress | Baseline fit RSS | Candidate fit RSS | Baseline traced peak | Candidate traced peak | Baseline fit (s) | Candidate fit (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 50 trees | 213.93 [213.77, 214.43] | 210.03 [209.63, 210.36] | 18.70 [18.69, 18.70] | 13.97 [13.96, 13.97] | 0.170 [0.152, 0.202] | 0.198 [0.185, 0.220] |
| 500 trees | 275.79 [275.78, 276.41] | 215.84 [215.27, 215.95] | 80.02 [80.02, 80.04] | 19.21 [19.21, 19.24] | 1.403 [1.343, 1.474] | 1.360 [1.280, 1.479] |

| Held-out workload | Baseline fit (s) | Candidate fit (s) | Paired fit change | Baseline → candidate fit RSS (MiB) |
| --- | --- | --- | --- | --- |
| Digits classification | 0.151 [0.124, 0.181] | 0.134 [0.126, 0.159] | −11.3% | 202.95 [202.65, 203.23] → 202.05 [201.93, 203.03] |
| Bike temporal regression | 0.098 [0.082, 0.108] | 0.104 [0.101, 0.138] | **+23.1%** | 209.29 [208.92, 209.56] → 207.80 [207.70, 207.82] |

| Held-out workload | Baseline predict (s) | Candidate predict (s) | Baseline → candidate predict RSS (MiB) | Score on both revisions |
| --- | --- | --- | --- | --- |
| Digits | 0.009 [0.008, 0.012] | 0.009 [0.009, 0.011] | 202.42 [202.09, 202.70] → 202.06 [201.93, 202.48] | Accuracy 0.793 [0.731, 0.807] |
| Bike | 0.004 [0.003, 0.004] | 0.003 [0.003, 0.004] | 203.30 [203.18, 203.95] → 200.83 [199.84, 201.00] | RMSE 1,229.2 [1,202.5, 1,246.2] rentals |

All 26 original pairs agreed exactly on scores and the digests of public
predictions, exported tree text and per-tree bootstrap indices. This includes
the eight combinations of workers, bootstrap and class weighting. The Bike
model predicted each day's total at noon. Removing the 9,470 hourly records
whose observation closed at or after the cutoff produced the same 183
held-out predictions after rebinding and refitting, and the same fitted tree
text on each revision.

The follow-up's four paired Bike fit changes per seed, in run order:

| Seed | Repeat 1 | Repeat 2 | Repeat 3 | Repeat 4 | Median |
| --- | --- | --- | --- | --- | --- |
| 4169 | +1.0% | +38.8% | −35.0% | +82.4% | +19.9% |
| 7523 | +6.5% | +32.0% | +11.0% | −22.4% | +8.8% |
| 8931 | +13.7% | −39.5% | −19.5% | +84.8% | −2.9% |

These subsecond fits varied in both directions on shared cloud CPU.
The diagnostic neither establishes a repeatable 23% slowdown nor overrides
the original gate. The measured candidate changes fit scheduling only. RSS
following fit includes memory retained by the process allocator. Parallel
worker peaks, total deployment memory and effects on deeper forests were
not measured.

## Reproduce

Use the project's locked benchmark dependencies, including psutil and
LightGBM (imported by the shared measurement helpers). The measured revisions
are `4386a2a` and `cf339b5`. Start in the reporting checkout. Obtain the
[UCI Bike Sharing archive](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
with SHA-256 `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`.
The digits data ship with scikit-learn.

```sh
git worktree add --detach ../forest-before 4386a2a
git worktree add --detach ../forest-measured cf339b5
python -m benchmarks.experiments.forest_fit_dispatch.replay --baseline ../forest-before --candidate ../forest-measured --bike /path/to/uci-bike.zip --output comparison.jsonl
python -m benchmarks.experiments.forest_fit_dispatch.replay --baseline ../forest-before --candidate ../forest-measured --bike /path/to/uci-bike.zip --output diagnosis.jsonl --diagnostic
PYTHONPATH=../forest-measured/src:. python -m benchmarks.experiments.forest_fit_dispatch.check_cutoff /path/to/uci-bike.zip
```

Use the same CPU affinity for every run. This run used Linux x86-64, an
Intel Xeon Platinum 8573C, logical CPUs 0 and 1, and a shared four-core
quota. Python 3.12.14, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1,
joblib 1.6.0 and psutil 7.2.2. Tree kernels used NumPy.

[Original observations](./observations.jsonl) · [Timing diagnostic](./timing-diagnostic.jsonl)
