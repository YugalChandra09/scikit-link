# Can canonical primary keys act as their own index?

## Protocol fixed before comparative measurement

On main `e9331e4`, a cProfile of constructing the MovieLens 100K database
and fitting/transforming the relational estimator at origin 0 recorded 0.121 s
in total and 0.060 s constructing the database. Building its two key indexes
took 0.023 s. The database already owns its columns in primary-key order.
For a strictly increasing one-column key, a binary search of that column
therefore returns a canonical row number directly. Compare that implementation
with unmodified main. Keep the existing implementation for all other keys.

Reserve the complete MovieLens 1M ratings archive (owner is film, target is
rating) and the PKDD'99 financial transactions (owner is account, target is
transaction amount). Each owner supplies its final observed event as the
label and the timestamp of that event as the strict prediction cutoff. Ties
are ordered by original event identifier. Use all owners, numeric count,
sum and mean of visible earlier events, and a single decision tree regressor
(max depth 4, seed 417). Use a disjoint random 75/25 owner split, seed 417.
Include a small control comprising the first 2048 rows of MovieLens 1M.
No labels, timings or memory from these cases guide implementation.

Use four fresh processes per revision and case on the same fixed CPU with
one thread. Alternate baseline/candidate order within each pair. Record
database construction, estimator fit (including training feature extraction),
and prediction (including test transformation) separately. Compute exact
digests of the split, names, features and predictions, and report held-out
RMSE. Report median and range of elapsed time and absolute sampled peak RSS.
Sampling every 5 ms can miss short peaks. Promote only with identical outputs
and a median paired database construction speedup of at least 10% on **each**
full dataset, overall peak RSS no more than 3% higher on either and total
elapsed time within 10% on all three cases. If a gate fails, retain only the
benchmark and record a negative result. Also check null/unknown and duplicate
keys, composite keys, persistence, and visibility at equal and future times.
