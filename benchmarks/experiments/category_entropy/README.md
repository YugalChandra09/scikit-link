# Does counting category codes reduce grouped entropy latency?

## Frozen protocol

Main e9331e4. A development profile of eight public, uncached transforms
with 3,072 owners, 96 events each, eight categories and seed 621 spent
165 ms sorting rows in the 182 ms entropy kernel (569 ms total transform).
The categorical entropy primitive receives nonnegative integer codes, so a
bounded dense histogram can count (group, code) pairs without sorting rows.
Use it only when the number of possible slots is at most the reached row
count. Feed the existing entropy calculation nonzero runs in the same group
and code order. Keep the existing sparse algorithm for all other inputs.

Compare baseline and frozen candidate in fresh, single-threaded processes
on one cloud CPU. Use two reversed-order pairs for each seed or temporal
origin. Time public fit, train transform, downstream learner fit and held-out
prediction (including transform), sample absolute RSS per phase. Disable
the expression cache for both variants. Record digests for train features
and held-out features/predictions. Require bit-identical matrices, missing
masks, predictions and scores. Partition before fitting. Never choose a
change or train a model using held-out outcomes.

- Synthetic binary classification. New seeds 73751 and 73752, 4,096 owners,
  120 events per owner, 3% missing categories and 75/25 stratified
  owner-disjoint split at seed 601. A noisy binary label indicates whether
  an owner's event distribution is concentrated. Use 12 categories (dense)
  or 4,096 (sparse). Include a 64-owner/8-event control with 12 categories.
- MovieLens 100K. Predict the next rating per film using the entropy of its
  prior star categories. Reuse the verified archive and historical population
  builder. Keep strictly earlier ratings, historical 14-day origins from
  1997-10-12 for training and reserved cutoffs 1998-01-18 and 1998-03-29.
  Check outputs against physical removal of events at/after the test cutoff.
  Report RMSE and the per-film historical-mean reference on each test batch.
- Fixed learners: 64 CPU LightGBM trees, one thread, seed 19, classification
  average precision and regression RMSE. Gate on median paired train
  transform latency improvement of at least 10% for dense synthetic and
  5% for MovieLens, at most 15% slowdown for sparse and small workloads,
  and median peak train-transform RSS growth below 8 MiB on each. Require
  public-oracle parity for ties, missing and absent groups. If the gates
  fail, keep the evidence and leave library code untouched.

## Results

The candidate met the frozen promotion rule. With the same train/test rows,
all feature and prediction hashes, missing masks and scores matched on all
16 pairs. The dense histogram visits occupied group/code slots in the same
order as the sorted runs. The real workload uses the five star levels as
categories. It measures feature cost under temporal validation. Historical
mean stars had lower RMSE than the entropy-only learner on both dates.

| Task | Paired transform time change, median [range] | Paired peak transform RSS change, MiB median [range] | Quality by seed or date |
| --- | ---: | ---: | --- |
| Dense synthetic | −51.87% [−67.21%, −40.13%] | −2.44 [−5.29, +0.96] | AP 0.90336, 0.90574 |
| Sparse synthetic | −0.35% [−5.69%, +64.76%] | −1.18 [−2.21, −0.28] | AP 0.90922, 0.88463 |
| Small synthetic | −9.18% [−19.46%, +31.88%] | +0.15 [−0.78, +0.57] | AP 0.89923, 1.00000 |
| MovieLens | −36.12% [−59.44%, −1.63%] | −2.70 [−6.98, −0.49] | RMSE 1.50340, 1.21504; historical mean 1.45836, 1.15987 |

For sparse seed 73751 the forward pair slowed from 124.40 to 204.96 ms,
and the reverse pair from 120.36 to 121.52 ms. Both pairs for seed
73752 were faster. The sparse path retains the original sort and adds
one maximum-code scan. These observations permit sizable timing variation
and establish no speedup on sparse inputs. Small-case AP uses only 16
test entities. The MovieLens score comparisons cover one real dataset.

| Task | Phase | Median wall time in ms, baseline → candidate | Median absolute peak RSS in MiB, baseline → candidate |
| --- | --- | ---: | ---: |
| dense | fit | 33.76 → 24.14 | 261.84 → 261.60 |
| dense | transform | 52.21 → 25.58 | 272.14 → 269.79 |
| dense | learner | 27.10 → 27.11 | 262.57 → 262.43 |
| dense | predict | 15.00 → 9.10 | 262.58 → 262.44 |
| sparse | fit | 27.90 → 22.41 | 280.12 → 279.14 |
| sparse | transform | 98.36 → 98.31 | 295.70 → 293.99 |
| sparse | learner | 27.04 → 27.15 | 275.24 → 274.32 |
| sparse | predict | 25.43 → 26.68 | 277.36 → 276.44 |
| small | fit | 7.66 → 6.69 | 182.95 → 183.19 |
| small | transform | 1.33 → 1.16 | 182.96 → 183.20 |
| small | learner | 8.86 → 6.76 | 187.64 → 187.83 |
| small | predict | 2.63 → 2.28 | 187.65 → 187.83 |
| movie | fit | 66.72 → 69.24 | 240.30 → 238.71 |
| movie | transform | 70.14 → 41.56 | 243.52 → 240.23 |
| movie | learner | 44.93 → 49.69 | 222.91 → 216.29 |
| movie | predict | 14.55 → 12.02 | 223.83 → 218.99 |

Each table entry summarizes four process pairs. The paired differences in
the first table and the differences of individual medians in the second
are distinct statistics. The learner budget was identical in all comparisons.
The optimization affects the optional entropy calculation; by default the
featurizer does not request it.

## Reproduce

Use the project's locked benchmark environment and the SHA-256-verified
MovieLens 100K zip already used by the [temporal benchmark](../aggregation/movielens.md).
From the reporting checkout, pin the launcher to one logical CPU. Use
separate clean checkouts for `e9331e4` and `4b2b3cb`.

```sh
python -m benchmarks.experiments.category_entropy.replay BASE CANDIDATE ML_100K_ZIP new-results.jsonl
python -m benchmarks.experiments.category_entropy.report new-results.jsonl
```

The [raw observations](./observations.jsonl) contain each phase's latency,
5 ms sampled peak RSS, split and output hashes. The single-feature worker
uses an explicit include filter because requesting entropy also permits
per-category counts in the catalog. Its initial unfiltered preflight hit
the one-feature assertion before fitting the learner, scoring, or saving
any observation. The development profile included those ordinary catalog
features. The public regression checks dense vs sparse occupancy using the
same nonempty groups, ties, ignored missing inputs, an all-missing group and
extra empty owners. Both MovieLens cutoffs matched physically pruned snapshots.

Linux x86-64, Intel Xeon Platinum 8573C, CPU 0, Python 3.12.14, NumPy
2.5.5, pandas 3.1.1, scikit-learn 1.9.1. BLAS/OpenMP/learner threads
were limited to one. Other checks shared the host quota on different CPUs.
