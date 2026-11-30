# Can a temporal prediction validate its population frame once?

## Prospective protocol

Baseline e9331e4. In a development profile of 40 public forest predictions
on 400 held-out customers (generator seed 439, 16 trees, depth 4), the warm
Numba path spent 68 ms validating X, 14 ms resolving entity/cutoff groups,
27 ms evaluating cached relational expressions and 51 ms computing forest
outputs (178 ms overall, profiled). Warm predictions made no calls to the
path walk or aggregate kernel. With the cache disabled, NumPy took 29 ms
walking paths and 108 ms aggregating in 40 predictions. The validation
reader independently wrapped the same native DataFrame twice with Narwhals.
Use the frame created for its names and shape to read its columns through the
existing column converter. Add no persistent state. Freeze this change before
scoring and retain the result if the rule below rejects it.

Use public predictions on the existing child/order temporal regression
generator (1,800 entities, 400 held out, independent seeds 78401 and 78402)
and real PKDD99 loan default (published folds 1 and 2, entity-disjoint
and target table excluded). Train 16 trees of depth four, one worker,
max_conditions=0 and random state 19 on each side. Pin one CPU and one
BLAS/OpenMP thread, use warmed Numba for fitting and prediction. Measure
each workload in four fresh-process pairs, two orders per seed/fold. Include
the full held-out batch and a singleton, with the default and disabled
expression cache. Time 60 public predictions per condition after two warmups.
Measure absolute process peak RSS and post-call RSS. Inspect released query
objects and the change in resident memory between calls 10 and 60. The
timing repetitions use fixed inputs and provide no extra quality samples.

Advance only if median paired warm-cache full-batch prediction latency falls
at least 5% on **both** schemas, median paired latency in each singleton or
cache-off control rises at most 10%, and peak RSS rises at most 4 MiB
(median per condition). Require exact predictions, leaf IDs and scores on
every pair and no retained query frame. Verify singleton/batch parity and
snapshot isolation with a changed event before the cutoff, an event exactly
at the cutoff and one after it. Do not retune on these splits. Fit time,
RMSE for the generator, ROC AUC and AP for PKDD99 are contextual measures.

## Decision

**Keep the baseline implementation.** Both full-batch warm-cache medians
improved, but neither reached the 5% threshold. For PKDD99 singletons the
median fell 6.72%. A subsequent change based on that subgroup would need its
own hypothesis and independent data. The code tested lives at commit
`aa7c14c`. The final change adds benchmark evidence and documentation only.

| Schema | Batch | Cache | Median latency (ms), base → candidate | Absolute peak predict RSS (MiB), base → candidate | Paired latency change %, median [range] | Paired RSS change MiB, median [range] | Candidate RSS change calls 10–60, MiB range |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| synthetic | full | on | 2.590 → 2.500 | 337.768 → 337.811 | -2.58 [-7.02, -0.08] | -0.48 [-56.36, +0.69] | 0.00…0.00 |
| synthetic | full | off | 6.169 → 6.243 | 337.771 → 337.814 | -0.07 [-2.20, +6.50] | -0.48 [-56.36, +0.69] | 0.00…0.00 |
| synthetic | one | on | 1.850 → 1.840 | 337.787 → 337.830 | -0.87 [-7.46, +4.66] | -0.48 [-56.37, +0.69] | 0.00…0.00 |
| synthetic | one | off | 2.775 → 2.648 | 337.787 → 337.830 | -4.28 [-9.79, -0.43] | -0.48 [-56.37, +0.69] | 0.00…0.00 |
| pkdd | full | on | 3.309 → 3.137 | 583.865 → 580.893 | -4.47 [-8.65, -2.54] | -2.48 [-6.50, +0.47] | 0.00…0.01 |
| pkdd | full | off | 9.648 → 9.481 | 583.869 → 580.898 | -1.13 [-6.04, +3.41] | -2.48 [-6.50, +0.48] | 0.00…0.00 |
| pkdd | one | on | 2.950 → 2.797 | 583.891 → 580.914 | -6.72 [-10.27, -1.07] | -2.48 [-6.51, +0.48] | 0.00…0.01 |
| pkdd | one | off | 4.697 → 4.407 | 583.891 → 580.914 | -3.21 [-9.95, -0.67] | -2.48 [-6.51, +0.48] | 0.00…0.00 |

Each cell uses four independent process pairs. The latency for one process
is the median of its 60 predictions. Percentage changes compare matching
processes before taking the median. The 3,840 timed predictions cover 64
conditions across 16 workers. Absolute RSS includes libraries, compiler,
database and model. One synthetic process pair differed by 56 MiB in
absolute RSS. The sampling interval is 5 ms. These observations cannot
isolate a transient allocation below that interval or establish a memory
saving from the patch. All 64 frame weak references expired after release.
RSS measured between calls 10 and 60 grew by at most 0.01 MiB on the
candidate. The memory observations cover 60 calls on a fixed query per condition.
Longer-lived services remain unmeasured.

Full-batch cached and uncached results provide an ablation of the *existing*
expression cache. On main, synthetic batch latency was 2.590 ms cached
versus 6.169 ms uncached. PKDD99 took 3.309 versus 9.648 ms. For the
400-customer development batch, cumulative Numba profile time across 40
calls gives the following breakdown. Rows are selected, disjoint phases;
the remainder includes column assembly, cache lookup and framework costs.

| Baseline phase | Warm cache (ms) | Cache disabled (ms) |
| --- | ---: | ---: |
| Validate the input frame | 68 | 74 |
| Resolve entity keys and cutoffs | 14 | 15 |
| Walk relational paths | 0 calls | 31 |
| Aggregate reached rows | 0 calls | 104 |
| Traverse trees and average outputs | 51 | 52 |

The learner, tree budget, split and predictions matched in all eight
revision pairs. RMSE on 400 synthetic entities was 1.75505 and 1.58400
for the two generator seeds. For 137 and 136 held-out PKDD99 accounts,
ROC AUC was 0.79416 and 0.93774, and average precision was 0.55802 and
0.71936. The published manual-feature LightGBM reference scored ROC AUC
0.92200 and 0.97906 at a different budget. These are historical reference
folds. PKDD99's undated tables use its published static visibility rule.
There is one real schema; this experiment measures inference overhead and
does not support a quality ranking.

| Schema | Median fit seconds, base → candidate | Median absolute fit peak MiB, base → candidate |
| --- | ---: | ---: |
| Synthetic | 0.870 → 0.820 | 337.47 → 337.51 |
| PKDD99 | 0.510 → 0.497 | 583.47 → 580.51 |

Fits include initialization of the backend in each process. Only prediction
has explicit warm-up calls. The snapshot control perturbs post-cutoff and
exact-cutoff events separately and together, then changes a visible reading. Alternating
the original, future-only and visibly modified database preserved the first
two predictions and flipped the output on the third as expected. A reused,
mutated singleton query also reflected its latest entity key. Run the
control with caches disabled and enabled.

A separate release check used a 64 KiB expression-cache budget and
256 successive 20-row queries with different nanosecond cutoffs. All
256 frame weak references expired on both revisions. At calls 32, 128 and
256, absolute RSS was 191.19, 191.34 and 191.43 MiB on main and 190.81,
190.97 and 191.07 MiB on the candidate. These single-process measurements
include Python allocator behavior and the growing weak-reference list.

## Reproduce

Run from the reporting checkout with the locked benchmark dependencies and
a local PKDD99 cache prepared by the existing dataset loader. Check out
`e9331e4` and `aa7c14c` separately. Pin the launcher to a single logical CPU.

```sh
python -m benchmarks.experiments.repeated_prediction.replay BASE CANDIDATE CACHE new-results.jsonl
python -m benchmarks.experiments.repeated_prediction.report new-results.jsonl
python -m benchmarks.experiments.repeated_prediction.check_snapshots
```

To run the snapshot control for either source tree, put its `src` first
on `PYTHONPATH` and keep this reporting checkout on the import path. Workers
used CPU 0 on an Intel Xeon Platinum 8573C, x86-64 Linux, Python 3.12.14,
NumPy 2.5.5, pandas 3.1.1, Narwhals 2.29.0, Numba 0.68.1,
scikit-learn 1.9.1 and psutil 7.2.2. Other
checks used different CPUs sharing the four-core quota. The public CLI worker
records full revisions, splits, probability or prediction and leaf hashes,
sampled peak and checkpoint RSS, median latency and 90th-percentile latency.
[Raw observations](./observations.jsonl).
