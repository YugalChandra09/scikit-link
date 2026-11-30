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

## Observed result

Both full histories passed the build-time and memory thresholds. All three cases passed the total-time threshold. The
median paired reduction in database construction time was 76.61% for MovieLens
and 65.39% for financial transactions. Overall sampled peak RSS fell by 8.06%
and 6.89%, respectively (paired medians). On the 2,048-event control the
paired build time rose 0.48%, while total time fell 0.60%. Four repeats support
a build-time improvement on these large inputs. They do not resolve a small
difference in prediction latency. Training features, held-out features,
feature names, split and predictions matched across every paired process.

The table gives medians and observed minima and maxima. Time is wall seconds
and RSS is absolute process MiB during the named phase. Total adds the three
elapsed times and uses the highest sampled phase peak. Reading, decoding
and preparing inputs precede the timers. Inputs remain resident. Quality
uses the fixed owner's last rating or transaction as the response and excludes
every tied event at its cutoff. The test RMSE stayed at 1.0313288 rating units
on MovieLens (3,706 films, 1,000,209 ratings), 2295.0119 amount units on
PKDD'99 (4,500 accounts, 1,056,320 transactions) and 1.1175855 on the small
control. This study tests computation and exact output parity.

| Dataset | Phase | Main s | Candidate s | Main MiB | Candidate MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| MovieLens 1M | build | 0.4894 [0.4530, 0.9841] | 0.1119 [0.1039, 0.1160] | 321.3 [321.2, 321.8] | 287.7 [287.2, 287.8] |
| MovieLens 1M | fit | 0.1362 [0.1358, 0.1614] | 0.1396 [0.1386, 0.1448] | 323.2 [323.2, 323.8] | 297.4 [297.0, 297.4] |
| MovieLens 1M | predict | 0.0151 [0.0139, 0.0170] | 0.0146 [0.0137, 0.0149] | 323.2 [323.2, 323.8] | 297.4 [297.0, 297.5] |
| MovieLens 1M | total | 0.6403 [0.6035, 1.1625] | 0.2674 [0.2569, 0.2722] | 323.2 [323.2, 323.8] | 297.4 [297.0, 297.5] |
| PKDD'99 | build | 0.6032 [0.5554, 0.8164] | 0.2085 [0.2071, 0.2203] | 373.3 [372.5, 373.6] | 338.8 [338.4, 338.9] |
| PKDD'99 | fit | 0.0685 [0.0632, 0.0754] | 0.0593 [0.0588, 0.0624] | 383.6 [382.9, 384.1] | 357.2 [357.0, 357.4] |
| PKDD'99 | predict | 0.0125 [0.0120, 0.0127] | 0.0122 [0.0115, 0.0127] | 383.6 [382.9, 384.1] | 357.2 [357.0, 357.4] |
| PKDD'99 | total | 0.6797 [0.6394, 0.9046] | 0.2800 [0.2774, 0.2955] | 383.6 [382.9, 384.1] | 357.2 [357.0, 357.4] |
| Small | build | 0.0116 [0.0098, 0.0166] | 0.0111 [0.0108, 0.0120] | 189.0 [188.5, 189.5] | 189.0 [188.4, 189.4] |
| Small | fit | 0.0108 [0.0101, 0.0112] | 0.0109 [0.0106, 0.0111] | 189.5 [188.9, 189.9] | 189.5 [188.9, 190.0] |
| Small | predict | 0.0022 [0.0020, 0.0026] | 0.0021 [0.0021, 0.0026] | 189.5 [189.0, 190.0] | 189.5 [188.9, 190.0] |
| Small | total | 0.0252 [0.0219, 0.0293] | 0.0243 [0.0235, 0.0252] | 189.5 [189.0, 190.0] | 189.5 [188.9, 190.0] |

## Reproduction

Use Python 3.12.14 with NumPy 2.5.5, pandas 3.1.1 and scikit-learn 1.9.1
in the project benchmark environment. The machine ran Linux x86-64 with an
Intel Xeon Platinum 8573C. The launcher inherited affinity to CPU 0 and
limited BLAS and OpenMP to one thread per process. Use separate checkouts for
baseline `e9331e4` and candidate `da2d8e8`. Run from a checkout containing
the replay script. Place the original [MovieLens 1M archive](https://grouplens.org/datasets/movielens/1m/)
at `DATA/ml-1m.zip` and the original semicolon-delimited
[financial transaction file](https://relational.fel.cvut.cz/dataset/Financial)
at `DATA/pkdd99/trans.asc`. The worker verifies their SHA-256 hashes.

```sh
python -m benchmarks.experiments.primary_key_index.replay BASELINE CANDIDATE DATA new-results.jsonl
python -m benchmarks.experiments.primary_key_index.report new-results.jsonl e9331e4c1a60de7e088fa8258651b5d3c869b6e2
```

The [24 raw rows](./observations.jsonl) retain the measurements and content
digests used to apply the gates. The large-input timings cover numerical
single-column primary keys. String keys, composite keys and relaxed duplicate
validation receive correctness checks. Their performance was not measured.
