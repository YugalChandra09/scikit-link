# Does successive absolute change improve predictions from event histories?

## Prospective evaluation

Baseline main e9331e4. Most numerical aggregates describe a distribution.
First, last and linear trend also describe direction, but two histories can
have identical marginal values, endpoints and slope while alternating at
different rates. Test the average absolute change between successive
nonmissing, strictly visible readings as one additional feature. Order by
event time, average readings at equal times, and return missing for fewer
than two distinct times. The unit is change per observed step. This is a
candidate for explicitly requested regular sequences. Irregular sampling
and missing intervals affect its interpretation.

Freeze the worker, formula and decision before reading either official test
split. Use two independent source families, the UCR FordA engine traces
and ECG5000 heartbeat traces, from their publisher-supplied TRAIN/TEST
files. A series is one owner; sample position is the event time, and the
cutoff lies one step after its last sample. Preserve all official rows,
labels, positions and splits. The test summary statistics or labels do not
inform the design. Keep every published class even when rare.

1. Baseline: count, mean, standard deviation, median, minimum, maximum, first,
   last and trend of each trace using RelationalFeaturizer. Freeze one
   single-thread LightGBM classifier, 100 trees, seed 19, all other defaults.
2. Candidate: baseline plus successive absolute change. Equal-width ablation:
   baseline plus mean absolute deviation around the series mean, which
   depends on the same units without chronological information. Same learner
   and split across all three variants.
3. Reference: the same LightGBM learner directly on the ordered trace
   positions. Also compare ordinary Euclidean 1-nearest neighbor on the raw
   trace, using only the training labels. These sources benchmark already
   segmented series; segmentation and subject independence are unverified.
4. Run each method twice in fresh CPU processes with reversed execution order,
   CPU affinity fixed, BLAS and learner threads one. Record feature
   construction, learner fit, complete prediction latency, absolute sampled
   peak RSS and prediction digests. Balanced accuracy is primary; report
   macro F1 and per-class recall and support. Timing repetitions do not
   create independent quality samples.
5. Promote only if the candidate improves balanced accuracy by at least one
   percentage point over base on each real dataset, beats the dispersion
   ablation on both, and median paired feature + fit + predict time is at
   most 1.35 times baseline on each. Require shuffle-of-storage invariance,
   solo/batch equivalence, cutoff equality/future exclusion, and an
   independent feature oracle on tied times and missing inputs. Reject
   production promotion on any failed gate. No resplitting or retuning.

## Decision

Keep the candidate in this benchmark. Balanced accuracy improved 13.565
percentage points over the nine baseline features on FordA and fell 0.952
points on ECG5000. Compared with adding just absolute deviation, the
candidate gained 14.547 points on FordA and lost 1.543 points on ECG5000.
Both paired time-ratio medians passed the cost gate (1.190 and 1.074).
The ECG5000 result failed both quality gates. The frozen classifier, feature
and decision rule received no adjustments after evaluation.

All four pipelines using LightGBM have the same 100-tree budget. The raw
tree control used 500 or 140 ordered columns instead of 9 or 10 summary
columns. It scored higher than the candidate on both datasets. On ECG5000
raw nearest neighbor had the highest balanced accuracy among these five
methods. These experiments establish neither a general-purpose feature
improvement nor a leaderboard ranking.

Each time/RSS cell below gives median wall seconds and absolute sampled peak
process MiB over two fresh processes. Feature construction includes building
the relational database and fitting/transforming the training population.
Raw references begin with the supplied trace vectors. Data loading is outside
all timers, resident data is included in RSS, and prediction includes the
held-out transform. The median paired time ratio uses the sum of all three
phase wall times from each process; the ratios were 1.201 and 1.178 on FordA
and 1.108 and 1.041 on ECG5000. LightGBM uses the installed defaults for
quantization, leaf limits and all other training settings.

| Dataset | Method | Balanced accuracy | Macro F1 | Features s / MiB | Learner fit s / MiB | Predict s / MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FordA | base | 0.57038 | 0.57027 | 3.7679 / 558.21 | 0.1045 / 479.44 | 0.2695 / 479.51 |
| FordA | successive_change | 0.70603 | 0.70437 | 4.4892 / 558.66 | 0.1334 / 479.87 | 0.2994 / 479.94 |
| FordA | absolute_deviation | 0.56056 | 0.56054 | 3.6112 / 558.41 | 0.1018 / 479.59 | 0.2817 / 479.65 |
| FordA | raw_trees | 0.78517 | 0.78529 | 0.0064 / 212.82 | 6.0795 / 282.21 | 0.0203 / 243.05 |
| FordA | raw_neighbor | 0.66341 | 0.66322 | 0.0047 / 212.53 | 0.0131 / 212.84 | 0.1216 / 219.37 |
| ECG5000 | base | 0.46331 | 0.49353 | 0.4719 / 276.21 | 0.2043 / 279.69 | 0.4915 / 308.02 |
| ECG5000 | successive_change | 0.45379 | 0.47856 | 0.4915 / 275.97 | 0.1973 / 275.35 | 0.5660 / 308.48 |
| ECG5000 | absolute_deviation | 0.46922 | 0.50219 | 0.5284 / 275.56 | 0.2126 / 279.03 | 0.4790 / 307.36 |
| ECG5000 | raw_trees | 0.51769 | 0.54783 | 0.0001 / 185.31 | 2.0612 / 206.79 | 0.1649 / 206.86 |
| ECG5000 | raw_neighbor | 0.54884 | 0.56509 | 0.0001 / 185.30 | 0.0070 / 185.46 | 0.0361 / 191.56 |

### Recall by class

| Dataset | Class | Test support | Base | Successive change | Absolute deviation | Raw trees | Raw neighbor |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FordA | -1 | 681 | 0.5727 | 0.6593 | 0.5859 | 0.7988 | 0.7181 |
| FordA | 1 | 639 | 0.5681 | 0.7527 | 0.5352 | 0.7715 | 0.6088 |
| ECG5000 | 1 | 2627 | 0.9787 | 0.9863 | 0.9920 | 0.9977 | 0.9966 |
| ECG5000 | 2 | 1590 | 0.9390 | 0.9415 | 0.9497 | 0.9396 | 0.9019 |
| ECG5000 | 3 | 86 | 0.2674 | 0.2326 | 0.2558 | 0.3140 | 0.3488 |
| ECG5000 | 4 | 175 | 0.1314 | 0.1086 | 0.1486 | 0.3371 | 0.4514 |
| ECG5000 | 5 | 22 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0455 |

ECG5000 minority classes 3 and 4 lost recall despite small gains on the two
largest classes. None of the summary learners recovered a class-5 test case
(22 available). Both repetitions returned identical predictions on each
method and dataset. These are two held-out scores from two distinct tasks.
The repeats measure runtime variation only.

## Reproduce

Use the official [FordA engine dataset](https://www.timeseriesclassification.com/description.php?Dataset=FordA)
and [ECG5000 heartbeat dataset](https://www.timeseriesclassification.com/description.php?Dataset=ECG5000).
Place the original archive downloads in a local directory as `FordA.zip`
and `ECG5000.zip`; the worker verifies their SHA-256 hashes. FordA has
3,601 training traces and 1,320 test traces of length 500. ECG5000 has 500
training and 4,500 test heartbeats of length 140. ECG5000 comes from **one
recording**, with interpolated, segmented beats. Its score cannot establish
transfer to new patients. Both datasets are classification benchmarks on
complete sequences rather than prospective monitoring of individual events.

From a checkout containing the worker, with the project's locked benchmark
dependencies, pin the launcher to one CPU and run:

```sh
python -m benchmarks.experiments.successive_change.check
python -m benchmarks.experiments.successive_change.replay ARCHIVE_DIR new-observations.jsonl
python -m benchmarks.experiments.successive_change.report new-observations.jsonl
```

The [20 raw observations](./observations.jsonl) preserve source, split and
prediction hashes, class supports, task scores and phase-specific costs.
The oracle checks ties at exact nanosecond resolution, missing and empty
groups, shuffled physical storage, training-owner isolation, single/batch
equivalence and strict-cutoff equality by physical deletion. The evaluation
used CPU 0 of an Intel Xeon Platinum 8573C on Linux x86-64, Python 3.12.14,
NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1 and LightGBM 4.7.0. Learner
and BLAS threads were limited to one. The 5 ms RSS sampling interval can
miss shorter allocation spikes. Long irregularly sampled series and extreme
numeric magnitudes remain untested.
