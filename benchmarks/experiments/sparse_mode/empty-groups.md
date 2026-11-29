# Sparse mode when almost all groups are empty

The original grouped reductions allocated an extra integer counter for every
query group. The fix allocates the additional counts by observed groups and
distinct categorical runs. The result vector and missing mask still span
every query group. The existing oracle test
`tests/integration/test_engine_oracle.py::test_modes_and_time_extremes_with_ties[32]`
uses tied frequencies across sparse codes, queries users 3 and 4 with no
events, and repeats user 0. With 32 possible category codes and at most
52 distinct visible event rows the sparse fallback executes. The oracle
uses an independent row-wise computation.

## Direct comparison with main

The primary question for this follow-up is whether the memory correction
regresses the already merged engine. Compare main at 2285f3e with the
bounded implementation at the same 100-tree budget on the four previous
workload families. Reserve fresh seeds 9451, 9452 and 9453 with reversed
paired order, and retain all results. Flag any change in prediction/feature
digests or a median paired end-to-end slowdown over 10% on any family.
These measurements supplement the original prespecified speed gate, whose
outcome on seeds 8351–8353 is reported separately.

## Memory measurements

A profile of the isolated oracle parameter observed **five resolved groups,
52 visible rows, a category code width of 32, two missing groups and three
groups with tied winners**. The dense condition (5 × 32 ≤ 52) is false.
The result is checked against the independent Python oracle.

For the RSS stress, one in 1,024 queried groups has events. Each active
group has eight readings and four category codes tied for the mode. The
kernel run has 8,388,608 groups (8,192 active). The end-to-end transform
has 524,288 queries (512 active). The public featurizer uses an explicit
include filter for a single mode column, fits on active entities, transforms
the shuffled full population, and checks every missing group and winning
label. The original focused speed experiment used a wider 63-column catalog.

| Case | Before #12 | First #12 revision | Bounded scratch |
| --- | ---: | ---: | ---: |
| Kernel, Linux process high-water RSS (MiB) | 255.28 ± 0.18 | 318.11 ± 0.35 | 255.52 ± 0.18 |
| Public transform, Linux process high-water RSS (MiB) | 260.68 ± 0.50 | 260.49 ± 0.19 | 260.64 ± 0.59 |

Each entry is mean ± population SD across three new processes (seeds
921–923, rotating variant order) on one pinned CPU with one learner/BLAS
thread. The largest group counter allocation in the original PR was 64 MiB
in the kernel case. Bounded scratch removed 62.59 MiB of observed high-water
RSS; the full-transform peaks on the smaller population differed by under
0.2 MiB. A 5 ms sampler missed part of the short-lived allocation.
[All 18 observations](empty-groups.jsonl) include both measurements,
elapsed seconds and output hashes. All three variants matched exactly.

Against the engine **before #12**, a fresh repetition of the original four
workloads on seeds 8351–8353 gave median paired feature-time improvements of
36.1% on uniform categories and 4.6% on skewed categories. The skewed run
missed the original 10% performance threshold. Total runtime on the wide
catalog improved 5.7%, and historical regression took 6.4% longer.
All 24 paired feature matrices, predictions and scores matched.
[Fresh original-baseline results](bounded.jsonl). The earlier 13.5% result
on skewed inputs applies to the original seeds and implementation.

## Comparison with merged #12

On three further population seeds (9451–9453) with two reversed-order
repetitions, the bounded version and merged #12 had identical training
matrices, predictions and scores in 24 paired observations. Median paired
fit-plus-predict time changed by −1.7% on uniform categories, +0.1% on
skewed categories, +1.4% on wide classification and −2.7% on history
regression. Both orders for uniform seed 9453 slowed down: **+29.64%** with
main first and **+51.70%** with the candidate first. Feature times were
0.460 → 0.633 s and 0.380 → 0.609 s, respectively. Learner-only times also
rose (0.097 → 0.126 s and 0.097 → 0.137 s) despite identical inputs.
These are two measured regressions. The original results stay in the table
and acceptance calculation.
This follow-up fixes an observed memory regression. It does not establish an
additional speedup. [Direct comparison with merged #12](bounded-vs-main.jsonl).

### Diagnostic replay of uniform seed 9453

We reran only that seed on the same Xeon, pinned to CPU 2 with one BLAS and
one learner thread. Eight sequential pairs used a fresh process per variant.
Main (`2285f3e`) ran first four times and the candidate (`302ce29`) ran first
four times, alternating across pairs. The generator, split and learner were
identical to the flagged observations. Split, training-matrix, prediction and
score fingerprints matched. Timing entries are mean ± population SD across
eight runs of each variant.

| Phase | Merged #12 (s) | Bounded candidate (s) |
| --- | ---: | ---: |
| Training features | 0.406 ± 0.024 | 0.401 ± 0.019 |
| Learner fit alone | 0.098 ± 0.006 | 0.095 ± 0.003 |
| Total fit | 0.504 ± 0.022 | 0.496 ± 0.019 |
| End-to-end prediction | 0.128 ± 0.005 | 0.127 ± 0.005 |
| Fit plus prediction | 0.632 ± 0.023 | 0.623 ± 0.021 |

The paired median difference in fit plus prediction was −1.55%, ranging
from −9.50% to +5.77%. With the candidate first, the median was −1.57%;
with main first, −1.55%. The rerun did not reproduce the magnitude of the two
original slowdowns; their cause remains unresolved. These additional pairs
are a diagnostic on an already inspected seed and are excluded from the
preregistered gate. Mean absolute RSS here was 344.62 ± 0.37 MiB on main
and 344.26 ± 0.65 MiB with bounded scratch. The roughly 63 MiB recovery
reported above belongs to the isolated kernel stress only.
[All 16 diagnostic observations](seed-9453.jsonl).

## Reproduction

Use the lockfile and one-thread CPU environment from the
[original speed experiment](README.md). The comparison used source checkouts
of `0b23e94` (before #12), `43028d2` (first sparse reduction, kernel also in
merged `2285f3e`) and the bounded kernel in `87ca2a1`. The measurement tree
`7002d44` had the identical kernel blob
`175d4e6038254bca82c88b316c6df093cd3ab3de`.
For each variant select the matching source directory. Keep the runner and
benchmark dependencies from the follow-up branch. On Linux, for example:

```sh
PYTHONPATH=../source-variant/src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 3 python -m benchmarks.experiments.sparse_mode.empty_groups kernel 921 bounded
PYTHONPATH=../source-variant/src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 3 python -m benchmarks.experiments.sparse_mode.empty_groups public 921 bounded
taskset -c 2 python -m benchmarks.experiments.sparse_mode.replay ../before-pr12 ../bounded ../bounded-results.jsonl --seeds 8351 8352 8353
taskset -c 2 python -m benchmarks.experiments.sparse_mode.replay ../merged-pr12 ../bounded ../main-comparison.jsonl --seeds 9451 9452 9453
```

Repeat the first two commands with seeds 922 and 923. Rotate the three
source trees between seeds and pass the variant name corresponding to
the chosen checkout. The kernel-only run isolates its temporary vectors.
The full transform includes database traversal, output encoding and
materialization. On platforms without Linux procfs the sampler still runs
and the kernel high-water reading is recorded as unavailable.

For the diagnostic, run `focused.py uniform 9453` once per source tree in
each of eight pairs. Use the two exact revisions above, CPU 2, the same
single-thread environment (including MKL and NumExpr), and alternate which
revision goes first.
