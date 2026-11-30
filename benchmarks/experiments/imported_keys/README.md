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
