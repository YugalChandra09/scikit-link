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
