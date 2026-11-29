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
