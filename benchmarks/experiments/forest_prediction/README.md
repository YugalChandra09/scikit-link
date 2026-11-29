# Forest prediction memory as tree count grows

## Protocol fixed before evaluation

Main at 250c2ed builds a list of all trees' per-row outputs before computing
their mean. For a batch of n rows, T trees and C classes this retains
8 n T C bytes of float64 outputs in addition to the features. Evaluate the
same trees and add their contributions in the same order, releasing each
per-tree output before evaluating the next. Forest diagnostics that display
individual trees still need the individual outputs.

Use the installed sklearn digits data (10-class classification), a static
two-hop binary relational task and a temporal relational regression task.
Reserve seeds 61701–61703. Generate relational data for 1,200 entities with
0–12 child rows and missing measurements. Split unique entities 75/25 for
quality. For digits stratify the 75/25 split. Fix model seed 19, depth 4,
64 trees for digits and 16 for relational workloads, one pinned CPU, NumPy
tree kernels and the existing default expression chunk size. Use each
holdout once for quality. Repeat holdout rows to measure 32,768 public
predictions for digits and 4,096 for each relational workload; repetitions
do not contribute new quality observations. Use two fresh-process pairs per
seed and workload, reversing execution order. Establish exact equality of
prediction bytes, scores, split identities and class order. Also compare
batch versus individual predictions on an independently fitted model.

Require at least 64 MiB lower median paired absolute prediction peak RSS on
the large digits batch, and no median paired prediction slowdown above 15%
on any family. Report the entire timing range, including unfavorable pairs,
fit and predict separately, and absolute RSS. Timing/RSS observations use
the existing phase sampler. Fit, inputs, metrics and memory budget stay fixed.
This is a memory experiment; equal predictions are the quality criterion.

## Results

On the 64-tree, 10-class batch the absolute peak during public prediction
fell from 413.38 to 265.63 MiB. The median paired reduction was 147.64 MiB.
The smaller relational batches produced peak differences under 1 MiB by
the same measure. All 18 paired comparisons had byte-identical prediction
arrays, split fingerprints and scores. Each batch also matched independent
single-row prediction and produced the same result for repeated queries.

The table reports phase medians (baseline → candidate) over six observations
per variant per family. Scores are means ± population standard deviations
over the three seeds, calculated once per unique held-out row. Fit includes
the expression search and tree training. Prediction includes evaluating
expressions and averaging the fitted trees. Phase RSS includes the process
and fitted model. The sampler polls every 5 ms, so short peaks can be missed.

| Workload | Fit (s) | Fit peak RSS (MiB) | Predict (s) | Predict peak RSS (MiB) | Score, both variants |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits, 10 classes | 0.579 → 0.584 | 238.87 → 239.79 | 1.074 → 0.496 | 413.38 → 265.63 | Macro F1 0.93154 ± 0.01861 |
| Static, two classes | 0.210 → 0.219 | 230.09 → 229.26 | 0.023 → 0.024 | 228.47 → 228.09 | AP 0.95695 ± 0.01035 |
| Temporal regression | 0.843 → 0.792 | 280.30 → 280.24 | 0.057 → 0.055 | 247.73 → 248.00 | RMSE 1.77799 ± 0.03330 |

Paired prediction time changed by −56.33% on digits (range −65.88% to
−18.54%), +3.71% on static data (−52.93% to +12.09%), and −7.70% on
temporal data (−45.66% to +56.72%). Short calls on the shared cloud machine
were variable. Differences in fit times are run variation; the fitted
algorithm did not change. [Raw paired observations](observations.jsonl)

A separate tree-count ablation held the digits split, 32,768 queries, class
count and seed (61701) fixed. With one tree the paired median peak increased
by 0.50 MiB; with 16 trees it fell by 24.84 MiB. With 64 trees the first two
primary pairs on that seed saved 147.3 and 147.9 MiB. This addresses the
temporary arrays for the running mean. Model storage, returned probability
matrices, per-tree diagnostic curves and expression evaluation can still
dominate. [One- and 16-tree observations](tree-count.jsonl)

### References and leakage

A sklearn RandomForestClassifier with the same 64 trees, depth 4, default
sqrt feature sampling, model seed, CPU count and splits achieved macro F1
0.91410 ± 0.02288 on digits. Only one real flat dataset and one budget were
compared. The change itself leaves the model's scores unchanged.

On the published PKDD99 loan-default seed-0/fold-0 split, both versions
refit the same 124-tree validation-selected configuration and gave the
same prediction digest on 137 loans (ROC AUC 0.91257). The replay verifies
the stored split digest, uses one CPU thread and does no new search. This
checks compatibility on one real relational fold. The existing benchmark
treats the undated disp and order tables as static.
[Published configurations and all-fold comparisons](../../results/pkdd99__loan_default.json)

A separate temporal regression control fitted 128 entities and queried two
unseen ones. Adding an event at the cutoff or later gave the same predictions
as relocating the visible event to the other entity for the probed entity.
Moving the event just before cutoff on that entity changed its prediction
from 5.9055 to 94.0945. Duplicated queries matched individual predictions.

## Reproduction

The estimator revisions are 250c2ed and 2684926, with protocol dc73d41.
Both used the project lockfile, Python 3.12.14, NumPy 2.5.5, scikit-learn
1.9.1 and psutil 7.2.2 on Linux (Xeon Platinum 8573C, 16 GiB cgroup).
Each process used affinity to CPU 2, one worker and one BLAS/OpenMP thread.
Use a fresh output file and run from the benchmark branch:

```sh
git worktree add --detach ../forest-before 250c2ed
git worktree add --detach ../forest-after 2684926
taskset -c 2 .venv/bin/python -m benchmarks.experiments.forest_prediction.replay ../forest-before ../forest-after ../forest-pairs.jsonl
.venv/bin/python -m benchmarks.experiments.forest_prediction.check ../forest-pairs.jsonl
.venv/bin/python -m benchmarks.experiments.forest_prediction.references
```

For the tree-count ablation run `observe.py digits 61701 --trees 1` and
`--trees 16` in separate processes twice, reversing variant order. Select
the implementation with `PYTHONPATH=<worktree>/src:.` on Linux. For PKDD99
run the references module with `--pkdd-cache <cache>` once per worktree.
