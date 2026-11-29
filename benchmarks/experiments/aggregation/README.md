# Relational aggregation experiments

The optimized default produced **byte-identical predictions in all 40 held-out
refits** using the published validation-selected parameters. On F1 DNF,
feature construction fell from 6.01 to 4.31 s and prediction from 0.687 to
0.475 s. In a separate high-fanout experiment, peak absolute RSS fell by
79.4 MiB. Small workloads and end-to-end RSS showed mixed results. The
optional 90-day history improved classification and hurt position regression.
[Defaults and ablations](#measured-results) · [Published configurations](#refit-with-the-published-configurations)

An [independent MovieLens time-split validation](movielens.md) compares the
combined tree against main after PR #9. It includes an independently computed
history-only reference and physical snapshot checks for temporal leakage.

## Protocol fixed before evaluation

The reference revision is aa3109eb23cee09ff7a2df4bc78cd36e10bb7590.
Use Python 3.12 and the same uv.lock for both checkouts. Use the project benchmark
CLI with LightGBM, one thread, defaults only (zero trials), its inner early
stopping and train-only final fits. Run seeds 0 and 1, five folds for PKDD'99
and the official split for each of rel-f1 driver-top3, driver-dnf and
driver-position. Use manual LightGBM on PKDD and entity-only LightGBM on F1.
Do not merge these runs with the published tuned scores. The real tasks are
reserved for the final comparison. Do not use outer scores to design changes.

The development profile uses synthetic classification (seed 17, 3,500 entities,
12–32 orders, five noise child columns, 3% missing values, depth three).
Measure catalog fit and transformation, learner fit and end-to-end prediction
separately on independent generated populations, in fresh processes. Compare
predictions as well as metrics, since equal scores alone can hide changed
predictions. For the quality experiment, test one additional 90-day history
window across temporal tasks under the same learner budget. A fixed window
can expose recent changes or add sampling noise in sparse histories. Keep it
opt-in. No model or parameter is chosen from the held-out scores.

Also check first and last event ordering when valid timestamps differ by one
nanosecond. At modern dates these times coincide after conversion to float64
Unix seconds. Compare exactness through the estimator on held-out entities
and retain the smallest-value tie break for genuinely identical timestamps.

## Reproduce

The run used a Linux 6.18.57 x86-64 cloud VM with an Intel Xeon Platinum
8573C, five visible vCPUs, a four-core CPU quota, 16 GiB cgroup memory and
glibc 2.41. Python was 3.12.14, uv 0.13.9, NumPy 2.5.5, SciPy 1.18.1,
scikit-learn 1.9.1, LightGBM 4.7.0, pandas 3.1.1, PyArrow 26.0.1, DuckDB
2.0.1, Numba 0.68.1, Narwhals 2.29.0 and psutil 7.2.2. The SHA-256 of
`uv.lock` was `e84387b9becb93d85f786e6b4d1bab301b739895f2e212c607bdd6a1addfcf86`.
The optional download used relbench 3.1.0 and huggingface-hub 2.5.0. The
generated-data runs used the default NumPy backend and 256 MiB value cache.

From the review branch, prepare the three estimator versions. All replay
commands use the same interpreter, with the requested checkout first on the
package search path. The phase scripts record the revision of the imported
estimator. Keep result folders outside the published benchmark directory.

```sh
uv sync --locked --all-extras --group benchmarks
uv pip install relbench==3.1.0 huggingface-hub==2.5.0
git worktree add --detach ../sklink-base aa3109e
git worktree add --detach ../sklink-csr cf74c7e
git worktree add --detach ../sklink-final 9739a4a
git clone https://github.com/jlacko/berka-dataset ../data/pkdd99
git -C ../data/pkdd99 checkout 77e9972a1ead107e5f42a91dd989d587bff055a4
```

The measured rel-f1
snapshot of `stanford-star/relbench-v1` was
`21d7284df2a9621c71f21bc4a1a30b7e8effb8dd`. Download this exact snapshot into the experiment cache. The replay driver uses
the local manifest and the matched refit verifies the recorded split digests.
The raw event and loan tables stay outside the repository.
[PKDD data mirror](https://github.com/jlacko/berka-dataset/tree/77e9972a1ead107e5f42a91dd989d587bff055a4)
and [RelBench data](https://huggingface.co/datasets/stanford-star/relbench-v1/tree/21d7284df2a9621c71f21bc4a1a30b7e8effb8dd).

```sh
uv run --no-sync python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='stanford-star/relbench-v1', repo_type='dataset', revision='21d7284df2a9621c71f21bc4a1a30b7e8effb8dd', allow_patterns='rel-f1/*', local_dir='../data')"
uv run --no-sync python benchmarks/experiments/aggregation/replay.py --baseline ../sklink-base --csr ../sklink-csr --candidate ../sklink-final --cache ../data --out ../measurements --part real
```

Repeat the last command with `--part native`, `--part phases` and
`--part traversal`. Phase and traversal measurements run sequentially, in a
fresh subprocess per observation. Pin the replay process to a single CPU to
match the cloud run. The three checkout orders rotate across seeds 101–103.
The model-quality runs and contract checks shared the cloud VM. Latencies
are descriptive. The raw observations retain the sampling variability.

## Where the time and memory went

On the development population, `cProfile` around the baseline estimator's
`fit_transform` recorded 0.269 s for 189 features. Sorting by group and value
took 0.056 s of internal time in nine calls. The group-index traversal also
allocated several integer vectors the length of the expanded relationship.
The changes target those operations in the shared NumPy engine.

For a one-to-many hop, each parent has a constant displacement between the
output index and the database's CSR child index. Expanding that displacement
once avoids keeping separate repeated starts and local positions. Modes use
a group-by-code histogram only when it has at most as many counters as input
rows. Sparse category codes keep the sort path. First and last reduce times
inside already contiguous groups and take the smallest value at the extreme
timestamp. The NumPy backend supplies exact integer event times for this step.
The catalog, estimator hyperparameters, cutoff comparisons and learner are
the same in all default runs.

The `phases` experiment uses a 75/25 entity split (seed 601), stratified for
classification. Each phase observation uses LightGBM with 100 trees on the
same training rows, with categorical columns identified to the learner.
The small and wide classification populations have approximately 12% positive
entities. Their category cardinalities are 4 and 1,024, with 6 and 24 events
per entity. The wide and history cases also have two items per event.
History uses 10,000 entities and a strict cutoff at day 270 of 365. The
nanosecond case isolates a known failure: a burst of eight observations,
one nanosecond apart, predicts a noisy continuation of its final value.
Its RMSE measures the consequence of correct ordering under this particular
data-generating process.

The traversal experiment was added after the end-to-end RSS readings showed
allocator reuse. It isolates the hypothesized working set with 2,048 entities,
160 daily events and 16 cutoffs, yielding 5,242,880 candidate (sample, event)
pairs. Fit the public featurizer on one example, then transform all 32,768
samples cold. The expected count at each cutoff is checked for every output.
Only sample order changes across repetitions. This is a component experiment.

## Measured results

Each score is mean ± population standard deviation over the harness splits. The two seeds on the official split gave identical scores at the precision recorded. They share a test set, so this dispersion does not estimate uncertainty over future seasons. PKDD uses the repository’s five stratified folds per seed. Transactions and cards are cut off at the loan date, while undated tables are used as supplied. This evaluates the repository’s loan protocol, without a prospective split across origination dates.

| Task | Metric | Measured reference | Base | Final | Final + 90 days |
| --- | --- | --- | --- | --- | --- |
| PKDD loan default | ROC AUC ↑ | 0.9321 ± 0.0488 | 0.9404 ± 0.0341 | 0.9404 ± 0.0341 | 0.9438 ± 0.0381 |
| F1 top 3 | ROC AUC ↑ | 0.6816 ± 0.0000 | 0.8178 ± 0.0000 | 0.8178 ± 0.0000 | 0.8376 ± 0.0000 |
| F1 did not finish | ROC AUC ↑ | 0.4771 ± 0.0000 | 0.7094 ± 0.0000 | 0.7094 ± 0.0000 | 0.7114 ± 0.0000 |
| F1 position | MAE ↓ | 4.2280 ± 0.0000 | 3.8958 ± 0.0000 | 3.8958 ± 0.0000 | 3.9598 ± 0.0000 |

The measured reference is manual LightGBM on PKDD and entity-only LightGBM on F1. Default scores matched the baseline on every individual split. The existing optional 90-day window helped all three classification tasks and hurt position regression. It increases feature construction and model costs. The branch keeps the original window default.

RelGNN reports 0.8569 ROC AUC on top 3, 0.7529 on DNF and 3.798 MAE on position. The defaults-only CPU runs fall short on all three, including the window experiment. The committed benchmark records also quote stronger leaderboard submissions with 0.9379, 0.8459 and 2.416852 respectively. Those submissions and the original five-seed, up-to-30-trial project runs used different training budgets. For example, the project’s tuned LightGBM featurizer already records 0.8743 on top 3. The separate refit experiment below holds the project’s validation-selected configurations fixed. [RelGNN, Tables 1 and 2](https://arxiv.org/html/2502.06784v2) and [project benchmark records](../../results/).

The following entries give mean final-fit time, mean prediction time and largest sampled RSS increase in MiB. Each triple is ordered **base / final / final with the 90-day window**. The harness clears the feature cache before the final fit and excludes the nested search from both timings. Its memory meter starts after the search and spans fit and prediction. Allocator reuse can yield a zero increase even with a large resident process.

| Task | Fit (s) | Predict (s) | RSS increase (MiB) | Features |
| --- | --- | --- | --- | --- |
| PKDD loan default | 0.417 / 0.414 / 0.651 | 0.068 / 0.063 / 0.092 | 1.3 / 0.0 / 0.1 | 276 / 276 / 382 |
| F1 top 3 | 2.438 / 2.3 / 3.326 | 0.584 / 0.529 / 0.679 | 0.9 / 27.0 / 2.7 | 692 / 692 / 1141 |
| F1 did not finish | 7.992 / 7.616 / 10.092 | 0.573 / 0.499 / 0.659 | 152.7 / 169.8 / 232.3 | 698 / 698 / 1147 |
| F1 position | 16.113 / 14.929 / 26.017 | 0.518 / 0.443 / 1.043 | 80.2 / 81.1 / 135.9 | 698 / 698 / 1147 |

Running the native tree through the existing synthetic CLI also gave identical scores across its ten folds per task. The classification ROC AUC was 0.8934 ± 0.0620 (fit 0.295 → 0.317 s, predict 0.002 → 0.004 s). Regression RMSE was 334.5753 ± 134.8893 (fit 0.386 → 0.365 s, predict 0.003 → 0.004 s). These generated tasks check the native estimator path. [All CLI score vectors, split digests and budgets](cli.csv).

### Component measurements

The table gives mean ± population SD across three fresh-process runs. Feature times include catalog fit and training transform. Learner fit uses the resulting features. Prediction includes transform and learner prediction. RSS columns are absolute process peaks sampled every 5 ms. Each cell gives **base → final**.

| Population | Features (ms) | Learner fit (ms) | Predict (ms) | Feature RSS (MiB) | Learner RSS (MiB) | Predict RSS (MiB) | Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 10.4 ± 0.9 → 11.1 ± 1.6 | 79.7 ± 5.7 → 79.7 ± 3.1 | 4.9 ± 0.2 → 5.0 ± 0.3 | 193.8 ± 0.3 → 193.8 ± 0.2 | 201.4 ± 0.3 → 201.4 ± 0.1 | 201.4 ± 0.3 → 201.4 ± 0.1 | 0.627 ± 0.103 → 0.627 ± 0.103 |
| wide | 84.0 ± 2.0 → 90.3 ± 11.3 | 143.5 ± 19.4 → 111.1 ± 1.6 | 44.2 ± 6.1 → 37.7 ± 5.1 | 248.6 ± 0.4 → 248.4 ± 0.3 | 252.7 ± 0.4 → 252.5 ± 0.2 | 252.8 ± 0.4 → 252.5 ± 0.2 | 0.773 ± 0.019 → 0.773 ± 0.019 |
| history | 232.4 ± 30.2 → 138.4 ± 6.9 | 438.6 ± 7.2 → 427.8 ± 13.3 | 82.3 ± 2.3 → 59.3 ± 1.3 | 317.0 ± 0.3 → 316.4 ± 0.8 | 321.1 ± 0.1 → 320.4 ± 0.8 | 321.1 ± 0.1 → 320.4 ± 0.8 | 0.436 ± 0.002 → 0.436 ± 0.002 |
| nanoseconds | 19.1 ± 1.5 → 15.4 ± 0.2 | 203.6 ± 11.3 → 199.9 ± 5.0 | 11.4 ± 0.2 → 10.3 ± 0.8 | 199.3 ± 0.1 → 199.1 ± 0.5 | 208.5 ± 0.2 → 208.4 ± 0.5 | 208.5 ± 0.2 → 208.5 ± 0.5 | 1.014 ± 0.030 → 0.120 ± 0.004 |

Scores are average precision for small and wide, and RMSE for history and nanoseconds. Training-feature and prediction SHA-256 digests matched for all nine small, wide and history comparisons. The constructed nanosecond diagnostic changes both as intended. The small and wide cases showed no consistent feature-fit speedup. Differences in learner-only timing with identical inputs reflect run variation. [Full observations](phases.jsonl).

### Ablating the traversal change

Fresh count-only transforms gave the following means ± population SD. Timing was noisier than memory (the first base run took 1.27 s). The output digests matched across variants for each shuffle, and every count matched its analytical expectation.

| Version | Transform (s) | Absolute RSS (MiB) | Rise above entry (MiB) |
| --- | --- | --- | --- |
| Base | 0.613 ± 0.468 | 465.5 ± 1.0 | 247.2 ± 0.7 |
| CSR change alone | 0.250 ± 0.086 | 385.5 ± 0.7 | 167.3 ± 0.5 |
| Final | 0.226 ± 0.043 | 386.1 ± 0.3 | 167.8 ± 0.3 |

Almost all of the measured memory saving on this workload comes from expanding a single displacement per parent. In the broader history pipeline, training-feature construction took 232 ± 30 ms on base, 207 ± 3 ms with the CSR change alone, and 138 ± 7 ms with all changes. Absolute RSS on that pipeline varied by less than 1 MiB. [Traversal observations](traversal.jsonl).

Home Credit and Elo require Kaggle competition data. The other RelBench datasets, the full leaderboard families, alternative GBDT search spaces, AutoML and GPU competitors were outside this measured run. No paid compute, private leaderboard or submission was used.

## Refit with the published configurations

This supplemental check replays **every** stored LightGBM featurizer configuration
and fitted tree count, with five seeds. Each task must match its published
SHA-256 digest of the splits and labels before any model can run. These were
the original validation-selected configurations from up to 30 trials per fold,
with 60 s per search for PKDD and 120 s for F1. Each replay uses a single CPU
thread and skips the search. The same parameters apply to all three variants,
including the larger window catalog. No method or configuration was selected
from replay scores. Use the replay command above with `--part matched`.

| Task | Base | Final | Final + 90 days |
| --- | --- | --- | --- |
| PKDD default | 0.9279 ± 0.0441 | 0.9279 ± 0.0441 | 0.9346 ± 0.0392 |
| F1 top 3 | 0.8743 ± 0.0146 | 0.8743 ± 0.0146 | 0.8786 ± 0.0137 |
| F1 DNF | 0.7103 ± 0.0143 | 0.7103 ± 0.0143 | 0.7317 ± 0.0043 |
| F1 position | 3.9148 ± 0.0384 | 3.9148 ± 0.0384 | 3.9836 ± 0.0461 |

The base replay reproduced every published split score at its recorded precision.
All 40 held-out prediction vectors (25 PKDD folds and 15 F1 seed/task fits)
were byte-identical between base and final. The top-3 replay also illustrates
why the learner budget matters: the five frozen configurations score higher
than RelGNN’s 0.8569, while the two-seed defaults score lower. The stronger
top-3 submission quoted in the project record scores 0.9379.

The table below gives base → final, mean ± population SD across the same folds.
Feature time includes the training transform and categorical encoding. Prediction
includes transform, encoding and learner prediction. The RSS peak is absolute
and covers the refit and prediction. One fresh process handles each task and
variant. The first fold can include lazy database construction and later folds
can reuse the allocator, as in a multi-fold application.

| Task | Features (s) | Learner fit (s) | Predict (s) | RSS (MiB) |
| --- | --- | --- | --- | --- |
| PKDD default | 0.42 ± 1.22 → 0.26 ± 0.69 | 0.29 ± 0.27 → 0.26 ± 0.27 | 0.080 ± 0.017 → 0.062 ± 0.006 | 523.2 ± 14.6 → 524.7 ± 13.4 |
| F1 top 3 | 1.09 ± 0.11 → 1.09 ± 0.18 | 0.57 ± 0.25 → 0.74 ± 0.40 | 0.633 ± 0.044 → 0.607 ± 0.094 | 397.7 ± 86.4 → 398.7 ± 86.6 |
| F1 DNF | 6.01 ± 1.41 → 4.31 ± 0.42 | 4.81 ± 3.57 → 3.63 ± 2.07 | 0.687 ± 0.120 → 0.475 ± 0.007 | 735.6 ± 46.5 → 729.9 ± 50.1 |
| F1 position | 5.70 ± 0.39 → 4.38 ± 0.32 | 17.34 ± 7.37 → 17.09 ± 7.51 | 0.977 ± 0.029 → 0.832 ± 0.079 | 559.9 ± 22.1 → 558.6 ± 21.0 |

The per-fold file includes the 90-day costs and prediction fingerprints.
[All 120 refits](matched.csv).

## Verification

Codex implemented the engine changes, tests and measurements and ran the
checks on the cloud VM. The Python 3.12 nox suite reported 1,663 passes,
eight skips and eight expected failures. The four affected oracle, leakage,
invariance and end-to-end featurizer test files passed under minimum direct
dependencies (44 tests) and without optional table libraries or Numba
(38 passes, six optional-table skips). Lint, types, the distribution build
and wheel smoke test, and the VitePress build passed. All 16 generated CLI
result documents validated against the benchmark schema. The added tests
use the public estimator and integration oracle. No unit tests were added.

The initial remote main was `aa3109e`. During evaluation main advanced to
`3c64d95` with documentation and contribution-template changes. Source,
dependencies, tests and benchmarks were identical between those two main
revisions. A Git merge-tree check found no branch conflict.
