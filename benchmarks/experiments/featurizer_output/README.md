# Materializing sample columns during relational prediction

## Prospective protocol

Compare main `56e25a401da21c17923eee39b9c631f5aae10f4e` against a single change to the public RelationalFeaturizer path: write sample columns into their destination in the output array. Fit validation, key identity, expression evaluation, output layout, data types and backend stay fixed. The development profile used 24,000 pandas queries with 64 synthetic numeric columns and two relational features, seed 137. In a pipeline with a depth-two tree, profiling measured 194 ms for fit on 4,096 rows and 102 ms for prediction. Sample encoding plus transform's own work took 42 ms of prediction (29 ms in the encoder and 13 ms in the caller); the source allocates a dense intermediate and copies it into the final output. No production defaults are being selected.

Reserve UCI HAR (561 numeric sensor features on the window plus aggregates over eight blocks of its x-axis body acceleration; official subject-separated train/test) and UCI Bike Sharing (calendar covariates, one entity per day with hourly counts, predict day total at noon, last chronological quarter held out). Classifier and regressor are public sklearn depth-two trees downstream of a RelationalFeaturizer. Do not tune either. Test pandas and Polars separately. Fix split membership and model seed 17. Query 32 or 16,384 rows by cycling a seeded permutation of the reserved population. Seeds 6197, 8221 and 9349 change query order only. Large batches repeat real held-out rows; they test inference scaling, not independent accuracy. Each baseline/candidate pair uses fresh processes on one CPU and one thread. Alternate invocation order across seeds and families.

Time fit, first prediction and median of five more predictions separately; sample absolute process RSS and phase increases, and report fit/predict peaks. Measure exact complete feature, feature-name, row-order, prediction and held-out-score parity across revisions and libraries. Physically truncate Bike events at each day's noon cutoff and compare transform and predict. Separately cover mixed sample types, nulls, unseen categories, output containers, passthrough disabled and fitted input conversion errors through public calls.

Promote only if, across three paired observations per comparison, both wide large-batch backends lose at least 20 MiB of median absolute prediction peak RSS or improve median steady prediction time by at least 15%. On every family/backend/size reject if paired median fit or steady prediction slows by more than 12% **and** 1 ms, or median fit/prediction RSS increases by more than 16 MiB. Require exact equivalence and the compatibility checks above. Scope any benefit to the covered workload. Preserve a failure without changing the thresholds or production code.

### Timing diagnostic fixed after the first comparison

The small Bike Polars run passed the joint regression limit but had a +28.16% (+0.48 ms) paired median steady prediction change. Repeat only that control at the same two revisions and with the same options and CPU affinity. For each of the three seeds run two new pairs in opposite orders (six pairs in total). Report all paired latency changes and the median. The primary gate and all original observations stay as registered.

## Result

**Keep direct materialization.** On the wide HAR batches, median paired peak prediction RSS fell by 51.74 MiB with pandas and 52.22 MiB with Polars. Median paired steady prediction time improved by 10.12% and 8.67%. Bike has only two sample covariates and two aggregates. On that narrow schema peak RSS changed by less than 1 MiB. The joint slowdown and memory guards passed in all eight cells. Preserve the small-control timing caveat below.

The baseline and candidate gave byte-identical ordered feature matrices, feature names, predictions and identical held-out scores on all 24 pairs, including across dataframe libraries. HAR accuracy was 0.53105 on 2,947 held-out rows after fitting on 7,352. Bike RMSE was 1,254.79 on 183 days after fitting on 548. Physically removing 9,470 hourly records at or after their owner's noon cutoff preserved the Bike features and predictions. These shallow learners check parity, not predictive competitiveness.

### Fit and prediction latency

Milliseconds, baseline → candidate. Each figure is the median [minimum, maximum] over the three fresh-process observations per revision. Each steady observation is itself the median of five calls. Cold is the first prediction after fit. Paired percentages in the decision are calculated within each seed, so they can differ from the ratio of the displayed medians.

| Dataset | Input | Rows | Fit ms | Cold predict ms | Steady predict ms |
| --- | --- | ---: | --- | --- | --- |
| HAR | pandas | 32 | 1255.3 [1200.7, 1285.1] → 1233.0 [1139.3, 1273.5] | 83.3 [76.4, 90.1] → 80.0 [79.3, 89.1] | 79.7 [79.5, 84.2] → 80.0 [75.6, 94.7] |
| HAR | pandas | 16,384 | 1256.9 [1178.9, 2005.8] → 1206.0 [1194.2, 1242.4] | 323.1 [280.2, 1103.0] → 269.0 [243.3, 271.8] | 283.6 [274.5, 327.9] → 273.1 [242.4, 294.7] |
| HAR | polars | 32 | 1373.0 [1136.0, 1652.5] → 1273.4 [1167.7, 1663.0] | 79.6 [66.1, 97.3] → 79.1 [69.4, 178.3] | 74.7 [63.1, 99.7] → 71.6 [62.8, 136.2] |
| HAR | polars | 16,384 | 1178.5 [1087.3, 1391.3] → 1187.2 [1126.6, 1286.3] | 284.2 [256.0, 966.8] → 339.8 [246.5, 423.8] | 286.0 [267.0, 334.0] → 272.4 [261.2, 284.3] |
| Bike | pandas | 32 | 26.1 [25.5, 26.3] → 21.7 [21.2, 24.9] | 3.0 [2.0, 3.3] → 2.3 [2.1, 2.7] | 2.5 [2.3, 3.1] → 2.8 [2.4, 3.1] |
| Bike | pandas | 16,384 | 24.9 [18.4, 26.0] → 22.0 [20.3, 26.2] | 13.1 [12.8, 13.2] → 12.8 [12.8, 13.9] | 13.8 [13.0, 15.7] → 14.0 [13.9, 14.1] |
| Bike | polars | 32 | 25.1 [19.6, 28.0] → 20.3 [17.3, 27.4] | 2.1 [1.9, 2.2] → 2.4 [2.1, 2.9] | 1.7 [1.6, 2.0] → 2.2 [2.1, 2.2] |
| Bike | polars | 16,384 | 19.4 [17.0, 22.2] → 18.7 [18.1, 28.7] | 14.4 [13.3, 14.7] → 13.8 [12.0, 15.0] | 14.9 [13.1, 15.5] → 12.6 [12.1, 14.3] |

### Peak process memory

MiB, baseline → candidate, median [minimum, maximum]. Fit and prediction run on the same fitted pipeline in a fresh process. The absolute prediction peak can include allocations retained from fit. The sampler runs every 5 ms, so brief peaks can be missed. The [raw observations](./observations.jsonl) also record increases above each phase's starting RSS.

| Dataset | Input | Rows | Fit peak MiB | Predict peak MiB |
| --- | --- | ---: | --- | --- |
| HAR | pandas | 32 | 331.2 [331.2, 332.0] → 315.3 [315.1, 315.6] | 299.9 [299.8, 300.7] → 283.9 [283.7, 284.3] |
| HAR | pandas | 16,384 | 402.2 [401.4, 402.6] → 385.8 [384.6, 385.9] | 511.4 [510.5, 511.8] → 460.0 [458.7, 460.1] |
| HAR | polars | 32 | 342.7 [342.2, 343.3] → 325.8 [325.6, 326.9] | 311.3 [310.8, 311.9] → 294.3 [294.2, 295.6] |
| HAR | polars | 16,384 | 413.4 [413.1, 413.5] → 395.9 [395.2, 396.3] | 522.5 [522.2, 522.6] → 470.0 [469.4, 470.5] |
| Bike | pandas | 32 | 219.1 [218.8, 219.5] → 219.0 [218.7, 219.3] | 219.1 [218.8, 219.6] → 219.0 [218.7, 219.4] |
| Bike | pandas | 16,384 | 218.8 [218.7, 219.1] → 218.1 [218.1, 218.5] | 218.9 [218.9, 219.2] → 218.1 [218.1, 218.6] |
| Bike | polars | 32 | 228.9 [228.8, 229.2] → 228.7 [228.2, 229.3] | 228.9 [228.8, 229.2] → 228.7 [228.2, 229.3] |
| Bike | polars | 16,384 | 229.6 [229.0, 229.9] → 229.1 [228.4, 229.4] | 229.6 [229.1, 229.9] → 229.1 [228.4, 229.4] |

### Small Polars timing follow-up

On Bike with 32 rows, initial steady predictions slowed by **0.48 ms (+28.16%)** in the paired median. This is below the joint 1 ms and 12% limit fixed before evaluation. Six fresh paired checks in both orders gave changes of +0.66, −0.27, +0.02, −0.22, +0.08 and +0.27 ms. Their median was +0.05 ms (+2.61%). This workload showed no reliable speedup. The wide-batch memory saving is the reason to retain the change. [Counterbalanced observations](./small-control.jsonl).

## Reproduction

Baseline `56e25a4`, frozen protocol `3641396`, measured candidate and harness `7d9648e`. Run from the reporting checkout with the locked benchmark and dataframe dependencies. Supply the [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) inner dataset ZIP as `uci-har-inner.zip` and the [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) ZIP as `uci-bike.zip`. The observer verifies both SHA-256 digests. HAR events are eight means of consecutive 16-sample blocks from each original 128-sample acceleration window. Bike includes only counts for hourly intervals that have closed strictly before noon. Archive ingestion, scoring and parity audits are outside the timed sections.

```sh
git worktree add --detach ../mat-before 56e25a4
git worktree add --detach ../mat-measured 7d9648e
PYTHONPATH=../mat-before/src:. python -m benchmarks.experiments.featurizer_output.profile
python -m benchmarks.experiments.featurizer_output.replay --baseline ../mat-before --candidate ../mat-measured --cache /path/to/data --out replay.jsonl
python -m benchmarks.experiments.featurizer_output.report replay.jsonl
PYTHONPATH=../mat-before/src:. python -m benchmarks.experiments.featurizer_output.check --save /tmp/mat-baseline.pkl
PYTHONPATH=../mat-measured/src:. python -m benchmarks.experiments.featurizer_output.check --load /tmp/mat-baseline.pkl
```

For the follow-up, call the measured observer with `bike polars 32 SEED` on each revision. For each seed run one pair in each order; seeds 6197 and 9349 start baseline-first, 8221 starts candidate-first. Impose the same CPU affinity and environment as the primary replay. The compatibility checker produced the same signature for fresh baseline/candidate fits and loaded baseline models, including nulls, unseen categories, nullable booleans, datetimes, labelled outputs, disabled passthrough and numeric input conversion errors.

Linux on an Intel Xeon Platinum 8573C, one logical CPU on a shared four-core cloud quota. One thread per math library and Polars. Python 3.12.14, NumPy 2.5.5, scikit-learn 1.9.1, pandas 3.1.1, Polars 2.2.0, psutil 7.2.2.
