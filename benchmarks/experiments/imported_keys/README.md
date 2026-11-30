# Can importing numeric keys silently change entity identity?

## Protocol frozen before the held-out comparison

On main `e9331e4` a parent key of 9007199254740993 in a NumPy, pandas
or Polars object column was returned as 9007199254740992.0. An unrelated
integer query for that neighbor retrieved the parent's value. Both pandas
and Polars UInt64 columns containing 18446744073709551615 were imported as
-1 and a query for -1 matched. All probes used Database and RelationalFeaturizer.

Keep the existing key storage contract (signed int64, float64 or string).
Retain in-range integer identity across imports, including numeric object
columns. Reject present integers outside the signed key range and mixed
object columns that cannot use either numeric representation losslessly.
Retain null handling and existing unknown/orphan policies. Do not alter
non-key feature inference, the API, models' serialized state or #27's lookup
implementation. Missing-only object columns offer no evidence of numeric
type. Test concrete dataframe dtypes as well as object arrays.

Reserve UCI Bike Sharing hourly records (pandas, composite day keys) and
UCI HAR body acceleration X recordings (Polars, a simple key per recording).
For Bike, predict the last observed hour's count from that day's strictly
earlier counts, train on the first 75% of days, test on the rest. Use the
official HAR train/test split and activity label for each complete sequence.
Use count, mean and standard deviation, a depth-4 decision tree, seed 1277,
one CPU thread. Include one null foreign key every 29th event in all layouts.
Compare ordinary nullable typed integers, ordinary integer object columns,
and a collision challenge. For the latter, parent keys are B+4r, child keys
B+4r+(r mod 2), B=2^53, with object children and typed integer parents.
Every odd-rank child's intended key is absent. Compare features and predictions
against an integer-only oracle after exact subtraction of B. This intervention
is deliberately constructed and does not describe native dataset ID values.

Four fresh process pairs per dataset/layout, alternating order, identical
affinity and environment. Measure public database build, fit and prediction,
median and range for wall time and absolute sampled peak RSS. Require zero
differences from the oracle, correct nullable/composite behavior, explicit
rejection without row values for unsupported keys, and prediction parity
when loading unaffected models from main in a separate process. In ordinary
controls require median paired total-time increase at most 25% plus 15 ms and
peak RSS increase at most 20 MiB. Report all stress costs; exclude the oracle
and source-file decoding from timing. Do not use held-out outcomes to tune.

## Results

All four ordinary controls met the registered cost and parity limits.
In the collision challenge, main attached histories to 90 of 183 held-out
Bike days and 1,473 of 2,947 held-out HAR recordings incorrectly. The
candidate agreed with the oracle on every training feature, test feature
and prediction in all 24 executions. In the stress cases the incorrect
histories changed all 183 Bike predictions and 1,117 HAR predictions.
The ordinary control scores were identical for both revisions (Bike RMSE
43.5284 and HAR balanced accuracy 0.44893). With the deliberately orphaned
keys, exact Bike RMSE was 59.8052 and exact HAR balanced accuracy 0.30702.
Higher apparent accuracy can result from linking the wrong records. These
are measurements of an intervention on real histories, not prevalence
estimates for the original archives.

The table reports median [minimum, maximum] over four fresh single-CPU
processes per cell. Time is elapsed seconds; memory is absolute sampled
peak process MiB. Total time sums the three phases and uses their highest
RSS. On the ordinary HAR object control, total time rose 2.1214 to 2.2127 s
and peak RSS rose 495.2 to 495.5 MiB. The oracle ran after all timed phases.
A 5 ms RSS sampler can miss shorter peaks.

| Dataset | Layout | Phase | Main s | Candidate s | Main MiB | Candidate MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| bike | typed | build | 0.0159 [0.0150, 0.0167] | 0.0166 [0.0144, 0.0180] | 219.2 [218.6, 219.8] | 219.1 [218.7, 219.7] |
| bike | typed | fit | 0.0175 [0.0152, 0.0188] | 0.0165 [0.0158, 0.0169] | 219.6 [219.0, 220.2] | 219.5 [219.1, 220.1] |
| bike | typed | predict | 0.0024 [0.0022, 0.0027] | 0.0025 [0.0021, 0.0026] | 219.7 [219.0, 220.2] | 219.5 [219.1, 220.1] |
| bike | typed | total | 0.0353 [0.0336, 0.0380] | 0.0350 [0.0338, 0.0371] | 219.7 [219.0, 220.2] | 219.5 [219.1, 220.1] |
| bike | object | build | 0.0331 [0.0322, 0.0373] | 0.0337 [0.0332, 0.0361] | 219.3 [218.4, 219.6] | 219.5 [218.6, 220.1] |
| bike | object | fit | 0.0171 [0.0161, 0.0207] | 0.0169 [0.0164, 0.0177] | 219.8 [218.9, 220.2] | 220.1 [219.1, 220.7] |
| bike | object | predict | 0.0024 [0.0022, 0.0029] | 0.0026 [0.0024, 0.0043] | 219.8 [218.9, 220.2] | 220.1 [219.1, 220.7] |
| bike | object | total | 0.0544 [0.0506, 0.0573] | 0.0537 [0.0526, 0.0565] | 219.8 [218.9, 220.2] | 220.1 [219.1, 220.7] |
| bike | collision | build | 0.0322 [0.0312, 0.0334] | 0.0339 [0.0335, 0.0378] | 219.3 [218.6, 219.8] | 219.7 [218.1, 219.8] |
| bike | collision | fit | 0.0163 [0.0155, 0.0183] | 0.0169 [0.0151, 0.0179] | 219.9 [219.0, 220.4] | 220.1 [218.6, 220.3] |
| bike | collision | predict | 0.0024 [0.0023, 0.0027] | 0.0021 [0.0021, 0.0021] | 219.9 [219.1, 220.4] | 220.1 [218.6, 220.3] |
| bike | collision | total | 0.0512 [0.0493, 0.0536] | 0.0529 [0.0508, 0.0577] | 219.9 [219.1, 220.4] | 220.1 [218.6, 220.3] |
| har | typed | build | 0.8391 [0.7197, 0.9190] | 0.6693 [0.6577, 0.7268] | 433.9 [433.2, 434.2] | 433.9 [433.6, 434.6] |
| har | typed | fit | 0.0931 [0.0886, 0.0968] | 0.0883 [0.0836, 0.0904] | 457.3 [457.0, 458.4] | 458.6 [458.2, 458.6] |
| har | typed | predict | 0.0200 [0.0189, 0.0237] | 0.0208 [0.0194, 0.0220] | 437.2 [436.4, 438.3] | 438.5 [438.1, 439.2] |
| har | typed | total | 0.9572 [0.8284, 1.0283] | 0.7804 [0.7649, 0.8310] | 457.3 [457.0, 458.4] | 458.6 [458.2, 458.6] |
| har | object | build | 2.0096 [1.9155, 2.1550] | 2.0911 [2.0050, 2.1340] | 470.6 [469.8, 471.3] | 470.8 [469.8, 471.2] |
| har | object | fit | 0.0965 [0.0910, 0.0998] | 0.0995 [0.0903, 0.1030] | 495.2 [494.6, 496.1] | 495.5 [494.4, 495.9] |
| har | object | predict | 0.0199 [0.0188, 0.0202] | 0.0202 [0.0188, 0.0242] | 475.2 [474.5, 476.1] | 475.4 [474.3, 475.8] |
| har | object | total | 2.1214 [2.0344, 2.2749] | 2.2127 [2.1142, 2.2572] | 495.2 [494.6, 496.1] | 495.5 [494.4, 495.9] |
| har | collision | build | 2.1479 [1.9305, 2.4829] | 2.1848 [1.9795, 2.2723] | 470.7 [470.5, 471.1] | 470.7 [470.0, 471.0] |
| har | collision | fit | 0.0949 [0.0859, 0.1300] | 0.0575 [0.0541, 0.0609] | 488.0 [487.8, 488.9] | 471.6 [470.9, 472.0] |
| har | collision | predict | 0.0215 [0.0190, 0.0268] | 0.0131 [0.0121, 0.0152] | 468.3 [468.1, 468.9] | 471.6 [471.0, 472.1] |
| har | collision | total | 2.2640 [2.0360, 2.6396] | 2.2552 [2.0459, 2.3484] | 488.0 [487.8, 488.9] | 471.6 [471.0, 472.1] |

## Reproduction and integration

Use Linux x86-64, Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, Polars 2.2.0 and
scikit-learn 1.9.1. The run used one core of an Intel Xeon Platinum 8573C,
with BLAS, OpenMP and Polars limited to one thread. Put the original
[UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
ZIP at `DATA/uci-bike.zip` and the inner `UCI HAR Dataset.zip` from the
[UCI HAR archive](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
at `DATA/uci-har-inner.zip`. Both checksums are in the worker. Use separate
checkouts for main `e9331e4` and the measured standalone import change
`a66e488`. The measured histories use pandas/Polars throughout. The later
Python-list fix handles a different entry point. The review branch also
includes the exact mixed numeric lookup dependency from PR #27.

```sh
python -m benchmarks.experiments.imported_keys.replay BASELINE CANDIDATE DATA new-results.jsonl
python -m benchmarks.experiments.imported_keys.report new-results.jsonl e9331e4c1a60de7e088fa8258651b5d3c869b6e2
```

The [48 observations](./observations.jsonl) contain per-phase costs and output
digests. Pin the replay launcher to one available CPU. Set POLARS_MAX_THREADS=1.
Use check.py's save mode on main and verify mode on the review revision in a
fresh process with the same local fixture. Only load a fixture you created
yourself. The check covers unaffected model predictions, sklearn cloning,
nullable composite keys, masked unsigned overflow and physical deletion at
the temporal cutoff.

The cross_revision.py probe imports an odd integer object key and looks up
its neighboring float. On both dataframe backends main, standalone #27, and
the standalone import fix each recorded one false entity match and one
misassigned foreign row. Combining both fixes produced zero of each on both
backends. Previously rounded source values and saved models trained on
corrupted histories require the original identifiers to recover.
