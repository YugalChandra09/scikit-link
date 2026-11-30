# Do mixed numeric keys preserve entity isolation?

## Frozen protocol

Main `e9331e4` returned a parent value for each of three missing keys through
`RelationalFeaturizer.fit_transform`. An int64 parent of 2^53+1 matched a
float64 query of 2^53, the reverse matched too, and an int64 maximum matched
a float64 query of 2^63. This violates exact equality of the supplied values
and can expose another entity's history. Correct equality for normalized
int64/float64 joins in either direction, including composite components.
Keep existing unknown-entity and orphan policies and the sklearn API.

Use MovieLens 100K ratings grouped by movie and PKDD'99 transactions grouped
by account as two independent distributions of real histories. Read all
events, order distinct owners by original ID, and assign dense ranks r.
Use origin B = 2^53. For integer parents assign B+4r+(r mod 2) and float
children B+4r. For float parents assign B+4r and integer children
B+4r+(r mod 2). In both stress cases odd ranks deliberately have no parent.
Also test ordinary matching int64 keys for both families. These are **key
encoding interventions** on real events. Neither source natively exhibits
the extreme-ID failure. Query the known parents, use the owner's final
timestamp as the strict cutoff and its final event as the target, breaking
ties by event row position. Split owners 75/25 with seed 823. Fit one
RelationalFeaturizer (count, sum, mean) and one depth-4 decision tree
regressor with seed 823. The oracle subtracts the common integer origin
from each represented key, exactly, and repeats the public pipeline with
small int64 keys; it must preserve the mathematical joins.

Run main and candidate in fresh, single-thread CPU processes. Run four
paired repetitions, alternating order, with the same process affinity.
Record database construction, fit and predict time and absolute sampled
peak RSS separately, median and range. Count test rows with differing
features and predictions against the exact oracle. Accept only exact
agreement in all cells, correct unknown/orphan handling and physical
cutoff isolation in independent unit-scale fixtures. On the ordinary
controls require median paired total elapsed overhead <=20% plus 10 ms
and median paired peak RSS increase <=10 MiB. Report stress-case costs
regardless of outcome. Do not tune learners, validate on test outcomes,
or interpret these engineered ID failures as an accuracy leaderboard.

## Results

The experiment completed 24 matched pairs. Across all 24 candidate runs,
training features, test features and held-out predictions matched the exact
oracle. Both ordinary controls met
their registered cost limits.

| Dataset | Encoding | Held-out rows | Rows with incorrect features, main → candidate | Incorrect predictions, main → candidate | Held-out RMSE, main → exact candidate |
| --- | --- | ---: | ---: | ---: | ---: |
| MovieLens 100K | Ordinary | 421 | 0 → 0 | 0 → 0 | 1.13724 → 1.13724 |
| MovieLens 100K | Integer or floating parent | 421 | 187 → 0 | 421 → 0 | 1.13724 → 1.23935 |
| PKDD'99 | Ordinary | 1,125 | 0 → 0 | 0 → 0 | 1,700.76 → 1,700.76 |
| PKDD'99 | Integer or floating parent | 1,125 | 552 → 0 | 1,125 → 0 | 1,700.76 → 1,071.06 |

The erroneous links also affected 586 training rows on MovieLens and 1,698
on PKDD'99 in each stress layout. Refitting on different histories can change
predictions for owners whose own features were correct. In MovieLens,
accessing histories belonging to another key produced a lower RMSE than the
exact model. RMSE measures prediction error and cannot validate a join.

### Runtime and memory

Values are medians [minimum, maximum] across four fresh processes for each
revision. RSS is the absolute peak process MiB sampled at 5 ms intervals.
Total time sums database construction, pipeline fit and complete prediction.
Oracle evaluation and input preparation are outside the timed phases. In
the stress cases the correction excludes intentionally orphaned events, so
the two learners process different histories. These times include that change
in workload. The integer-parent PKDD case used 8.4 MiB more median peak RSS
during database construction. On ordinary MovieLens inputs the median total
time rose from 79.4 to 87.3 ms.

| Dataset | Parent layout | Phase | Main s | Candidate s | Main MiB | Candidate MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MovieLens | ordinary | build | 0.0488 [0.0444, 0.0518] | 0.0589 [0.0485, 0.0781] | 203.9 [203.8, 204.1] | 204.2 [203.7, 204.5] |
| MovieLens | ordinary | fit | 0.0273 [0.0223, 0.0330] | 0.0260 [0.0236, 0.0304] | 205.2 [204.9, 205.4] | 205.6 [205.1, 205.9] |
| MovieLens | ordinary | predict | 0.0030 [0.0030, 0.0035] | 0.0033 [0.0032, 0.0035] | 205.2 [204.9, 205.4] | 205.6 [205.1, 205.9] |
| MovieLens | ordinary | total | 0.0794 [0.0697, 0.0878] | 0.0873 [0.0774, 0.1117] | 205.2 [204.9, 205.4] | 205.6 [205.1, 205.9] |
| MovieLens | integer parent | build | 0.0577 [0.0506, 0.0591] | 0.0529 [0.0465, 0.0563] | 204.0 [203.7, 204.1] | 204.8 [204.6, 205.1] |
| MovieLens | integer parent | fit | 0.0283 [0.0256, 0.0295] | 0.0163 [0.0160, 0.0172] | 205.4 [205.1, 205.5] | 205.2 [205.0, 205.5] |
| MovieLens | integer parent | predict | 0.0032 [0.0030, 0.0034] | 0.0025 [0.0024, 0.0026] | 205.4 [205.1, 205.5] | 205.2 [205.0, 205.5] |
| MovieLens | integer parent | total | 0.0898 [0.0795, 0.0907] | 0.0717 [0.0650, 0.0760] | 205.4 [205.1, 205.5] | 205.2 [205.0, 205.5] |
| MovieLens | float parent | build | 0.0547 [0.0488, 0.0564] | 0.0606 [0.0553, 0.0619] | 204.0 [203.7, 204.4] | 203.8 [203.7, 204.2] |
| MovieLens | float parent | fit | 0.0262 [0.0221, 0.0365] | 0.0173 [0.0166, 0.0179] | 205.4 [205.1, 205.9] | 204.3 [204.2, 204.7] |
| MovieLens | float parent | predict | 0.0032 [0.0030, 0.0033] | 0.0029 [0.0026, 0.0032] | 205.4 [205.1, 205.9] | 204.3 [204.2, 204.8] |
| MovieLens | float parent | total | 0.0858 [0.0739, 0.0928] | 0.0807 [0.0753, 0.0821] | 205.4 [205.1, 205.9] | 204.3 [204.2, 204.8] |
| PKDD'99 | ordinary | build | 0.4628 [0.4604, 0.5274] | 0.4538 [0.4464, 0.4771] | 397.8 [397.5, 398.1] | 397.9 [397.8, 398.2] |
| PKDD'99 | ordinary | fit | 0.1501 [0.1386, 0.1537] | 0.1488 [0.1330, 0.1492] | 408.3 [407.9, 408.6] | 408.4 [408.3, 408.6] |
| PKDD'99 | ordinary | predict | 0.0155 [0.0144, 0.0161] | 0.0165 [0.0158, 0.0171] | 408.3 [407.9, 408.6] | 408.4 [408.3, 408.6] |
| PKDD'99 | ordinary | total | 0.6304 [0.6261, 0.6804] | 0.6187 [0.5965, 0.6428] | 408.3 [407.9, 408.6] | 408.4 [408.3, 408.6] |
| PKDD'99 | integer parent | build | 0.5680 [0.5249, 0.6363] | 0.4713 [0.4622, 0.5073] | 398.2 [397.7, 398.4] | 406.6 [406.2, 406.7] |
| PKDD'99 | integer parent | fit | 0.1419 [0.1362, 0.1541] | 0.0751 [0.0731, 0.0862] | 408.6 [408.1, 408.8] | 407.0 [406.7, 407.2] |
| PKDD'99 | integer parent | predict | 0.0157 [0.0148, 0.0160] | 0.0093 [0.0085, 0.0100] | 408.6 [408.1, 408.8] | 407.0 [406.7, 407.2] |
| PKDD'99 | integer parent | total | 0.7341 [0.6778, 0.7872] | 0.5557 [0.5438, 0.6034] | 408.6 [408.1, 408.8] | 407.0 [406.7, 407.2] |
| PKDD'99 | float parent | build | 0.5569 [0.5168, 0.6915] | 0.5500 [0.5410, 0.7664] | 398.2 [397.7, 398.5] | 398.2 [397.7, 398.7] |
| PKDD'99 | float parent | fit | 0.1456 [0.1398, 0.2228] | 0.0777 [0.0760, 0.0822] | 408.6 [408.2, 408.9] | 398.6 [398.1, 399.0] |
| PKDD'99 | float parent | predict | 0.0168 [0.0142, 0.0216] | 0.0098 [0.0091, 0.0101] | 408.6 [408.2, 408.9] | 398.6 [398.1, 399.0] |
| PKDD'99 | float parent | total | 0.7623 [0.6734, 0.8472] | 0.6402 [0.6271, 0.8525] | 408.6 [408.2, 408.9] | 398.6 [398.1, 399.0] |

## Reproduce

The run used Linux x86-64 on one Intel Xeon Platinum 8573C core, Python
3.12.14, NumPy 2.5.5, pandas 3.1.1 and scikit-learn 1.9.1. Pin the replay
launcher to one available CPU (CPU 0 here). The launcher sets one BLAS and
OpenMP thread per worker. Use separate checkouts of main `e9331e4` and
candidate `781febd`, with the same benchmark dependencies. Put the original
[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) archive at
`DATA/ml-100k.zip` and the original semicolon-delimited
[PKDD financial data](https://relational.fel.cvut.cz/dataset/Financial)
at `DATA/pkdd99/trans.asc`. The workers verify both inputs by SHA-256.

```sh
python -m benchmarks.experiments.mixed_numeric_keys.check
python -m benchmarks.experiments.mixed_numeric_keys.replay BASELINE CANDIDATE DATA new-results.jsonl
python -m benchmarks.experiments.mixed_numeric_keys.report new-results.jsonl e9331e4c1a60de7e088fa8258651b5d3c869b6e2
```

The [raw observations](./observations.jsonl) include split and prediction
digests, exact-oracle digests, differing row counts and phase-level costs.
The independent physical-deletion check exercises positive and negative keys
at five scales with simultaneous and future events, shuffled query order
and single-row prediction batches. The integration regression tests the
default rejection policy and relaxed behavior on simple and composite keys.

The implementation acts at lookup time on normalized int64 and float64
columns. Import can already lose information in numeric object columns and
in unsigned integers above the signed 64-bit maximum. Two separate probes
confirmed this on the candidate. Use a typed int64 column for signed IDs
in range, or string identifiers on both sides for larger values. Rebuild
in-memory databases and refit models previously affected by incorrect links.
