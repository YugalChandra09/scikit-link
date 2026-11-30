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
