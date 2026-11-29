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
