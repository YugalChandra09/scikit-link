# Does elapsed time relative to an entity's usual interval improve return forecasts?

## Protocol frozen before scoring

Base c16d00e0d8b4a010276ff0ce24556e93c334b746. The existing temporal catalog already exposes days since the first and last event; count distinguishes an empty history from an old observation. Test a different representation: divide days since the last event in the preceding 56 days by the mean completed inter-event gap in those days. The latter equals (age of first minus age of last)/(count minus one). Use NaN for fewer than two distinct times or a nonpositive span. Raw counts and ages remain available. This ratio may let shallow trees share a threshold across entities with different event frequencies. No entity identity, learned prior or dataset-specific parameter enters the feature.

Reserve [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) purchases (identified customer, positive quantity and price, uncancelled invoice) and [SNAP CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html) outgoing messages. Collapse identical timestamps per customer/sender. The cohort at each cutoff is everyone with at least one qualifying event strictly earlier, including entities inactive in the 56-day window. Target: at least one qualifying event in the next seven days. Treat recorded timestamps as availability, in the source clock (UTC for the Unix timestamps). Take the last Monday-starting week fully within the recorded timestamp extent and the week four weeks earlier. Fit on eight preceding nonoverlapping weekly target periods that end by the forecast origin. Later refits can use labels that have since become known. No reserved outcomes or occurrence times enter queries. Treat the two families as the units of replication.

Compare scikit-link RelationalFeaturizer pipelines with HistGradientBoostingClassifier (primary) and LightGBM (replication). For both use 64 rounds, learning rate 0.1, depth 3, at most eight leaves, min leaf 20, seed 47, no early stopping or search, CPU with one thread. Within each learner compare (1) raw count and first/last ages, all-time and 7/28/56-day windows, (2) the same columns plus raw 56-day last age restricted to the candidate's support (missingness ablation), and (3) the same columns plus the cadence ratio. Also score a transparent stationary-rate forecast, 1−exp(−count56/8). Keep its assumptions separate from the learned forecasts.

Primary metric average precision (AP) with Brier score for calibration. Require mean origin AP gain of at least 0.005 absolute versus raw in *each* family for the primary learner and a positive mean gain for LightGBM in each family; beat the support ablation on average in both primary families. Reject if any primary origin loses more than 0.005 AP versus raw, or either family's mean Brier score worsens by more than 0.002. Require exact repeated predictions and physical snapshot checks. Median fit-plus-predict wall time must stay within 1.25 times primary raw, and peak RSS within 1.15 times, on each family. Use two fresh processes per method/origin, reversing method order on the repeat. No tuning on these windows. Keep a failure as benchmark evidence only.

Check strict visibility at every training and evaluation cutoff using physical deletion and a separate grouped calculation for the cadence feature. Refit on an outer snapshot; check pipeline cloning and persistence and repeat digests. Include a constructed boundary case with zero, one, old, equal-time and future events. Report raw per-origin/ablation scores, fit and predict latency, absolute process RSS, dispersion, temporal availability assumptions and the decision.

### Technical correction before scoring

The first physical-snapshot audit stopped on its independent interval oracle: subtracting two ages already divided into days lost precision for short inter-event gaps after long silences (e.g. 48,112.0000002 versus 48,112). Subtract the original integer-valued second timestamps before forming the ratio. The formula, oracle tolerance, splits, budgets and gates remain as frozen. Discard the incomplete first block and repeat in the specified orders before inspecting quality scores.

## Decision

**Keep cadence normalization as an experiment.** With the primary histogram boosting learner, mean average precision increased by 0.011398 on outgoing messages and 0.004171 on purchases. The prespecified minimum was 0.005 in each family. On purchases the per-week changes were +0.000893 and +0.007450. LightGBM gained 0.005553 on messages and 0.000613 on purchases on average; its purchase AP dropped from 0.368660 to 0.366197 in the second week. Neither repeated timing runs nor narrowly missing an admission gate provide independent evidence of generalization.

The support-only ablation adds last age for exactly the same entities that have defined cadence. Mean primary AP improvements of cadence over that ablation were 0.010695 (messages) and 0.003447 (purchases). In the first messaging week the ablation outperformed the ratio, 0.595616 versus 0.593468. Only 675/3,965 and 870/4,267 purchase queries, and 274/1,320 and 240/1,344 message queries, had two or more distinct events inside 56 days.

### Held-out quality

Each cell gives **average precision / Brier score**. Higher AP and lower Brier are better. Each column is a separate seven-day forecast. Models predict known entities only. The event rates were 9.10%, 11.04%, 6.82% and 3.94% respectively.

| Method | Retail Oct 31, 2011 | Retail Nov 28, 2011 | Messages Sep 20, 2004 | Messages Oct 18, 2004 |
| --- | ---: | ---: | ---: | ---: |
| Stationary rate | 0.20938 / 0.08022 | 0.27796 / 0.09016 | 0.51674 / 0.06979 | 0.34940 / 0.06370 |
| Histogram boosting, raw | 0.28910 / 0.07496 | 0.36142 / 0.08508 | 0.58024 / 0.04047 | 0.48142 / 0.02762 |
| Histogram boosting, support only | 0.28678 / 0.07496 | 0.36519 / 0.08500 | 0.59562 / 0.03984 | 0.46745 / 0.02835 |
| Histogram boosting, cadence | 0.29000 / 0.07489 | 0.36887 / 0.08467 | 0.59347 / 0.03994 | 0.49099 / 0.02756 |
| LightGBM, raw | 0.29080 / 0.07490 | 0.36866 / 0.08476 | 0.58739 / 0.04037 | 0.48701 / 0.02755 |
| LightGBM, support only | 0.29337 / 0.07479 | 0.36339 / 0.08496 | 0.59248 / 0.04037 | 0.46894 / 0.02822 |
| LightGBM, cadence | 0.29449 / 0.07472 | 0.36620 / 0.08489 | 0.59237 / 0.04015 | 0.49314 / 0.02741 |

### Resource cost

Seconds and absolute process RSS (MiB), median [min, max] across the two origins and two fresh-process repeats. Fit includes relational transformer fitting and training. Predict includes relational transformation, any extra column, and class probabilities. Normalizing the archives, constructing the shared database and constructing cohorts and targets are outside the timers. RSS includes the process and database already in memory and is sampled every 5 ms. Full phase readings are in the [raw observations](./observations.jsonl).

| Family | Method | Fit s | Predict s | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: |
| Retail | Stationary rate | 0.028 [0.026, 0.030] | 0.009 [0.008, 0.009] | 216.549 [215.297, 216.566] |
| Retail | Histogram boosting, raw | 0.285 [0.255, 0.348] | 0.016 [0.015, 0.017] | 226.670 [226.297, 228.617] |
| Retail | Histogram boosting, support only | 0.294 [0.269, 0.305] | 0.016 [0.015, 0.017] | 225.578 [224.387, 227.094] |
| Retail | Histogram boosting, cadence | 0.297 [0.279, 0.312] | 0.018 [0.018, 0.020] | 225.689 [223.762, 228.047] |
| Retail | LightGBM, raw | 0.263 [0.258, 0.300] | 0.013 [0.012, 0.015] | 229.480 [227.930, 230.480] |
| Retail | LightGBM, support only | 0.271 [0.261, 0.312] | 0.015 [0.014, 0.016] | 230.010 [229.621, 231.590] |
| Retail | LightGBM, cadence | 0.285 [0.259, 0.299] | 0.013 [0.012, 0.017] | 230.012 [228.984, 231.293] |
| Messages | Stationary rate | 0.014 [0.013, 0.014] | 0.012 [0.010, 0.013] | 217.641 [217.387, 217.895] |
| Messages | Histogram boosting, raw | 0.196 [0.169, 0.220] | 0.012 [0.011, 0.013] | 236.303 [235.512, 237.070] |
| Messages | Histogram boosting, support only | 0.182 [0.178, 0.199] | 0.012 [0.010, 0.012] | 235.666 [235.410, 236.457] |
| Messages | Histogram boosting, cadence | 0.182 [0.175, 0.201] | 0.011 [0.010, 0.013] | 236.396 [235.285, 237.355] |
| Messages | LightGBM, raw | 0.166 [0.156, 0.181] | 0.010 [0.009, 0.011] | 238.910 [238.246, 239.270] |
| Messages | LightGBM, support only | 0.159 [0.141, 0.164] | 0.011 [0.010, 0.013] | 238.615 [238.254, 239.035] |
| Messages | LightGBM, cadence | 0.169 [0.140, 0.186] | 0.010 [0.009, 0.012] | 238.789 [238.609, 239.020] |

Median fit-plus-predict time ratios versus primary raw were 1.053 on retail and 0.931 on messages. RSS ratios were 0.996 and 1.000. Primary mean Brier differences were −0.000239 and −0.000295 respectively. The resource and calibration gates passed.

## Visibility and API checks

The learners see twelve raw columns: count, days since first event and days since last event for unbounded history and the three windows. The featurizer produces the windowed counts and extrema over a numeric copy of the event timestamp. A scikit-learn FunctionTransformer turns extrema into ages, drops absolute time, and adds one column in the two experimental arms. Identity is used only to link records. For an empty window, counts are zero and ages missing. A single visible time has defined age but undefined cadence. Counting distinct instants prevents repeated simultaneous lines or messages from manufacturing a gap.

Across the four origins, all 28 method/origin comparisons reproduced their exact probability vectors in reverse-order repeats, with identical train/test keys and labels. For all 36 origin/cutoff checks (some dates overlap), a database containing only events strictly before the cutoff produced the same features. The independent oracle sorts individual event times and takes the mean of their consecutive differences. The four outer snapshots removed 508, 630, 538 and 130 outcome-week events, respectively. Rebinding and refitting the two cadence pipelines on truncated data, as well as cloning and a pickle round trip, preserved probabilities. The synthetic boundary check covers the inclusive lower window bound, events exactly at and after prediction, and previously seen owners with zero or one in-window event.

These archives supply event timestamps. They do not identify ingestion delays or subsequent corrections. The targets measure observed return within a week, and a known entity may leave the source population. The results concern those tasks and two windows per source.

## Replay

Start from the reporting checkout and the project's benchmark dependencies, with pandas, pyarrow and openpyxl for the Excel source. Save the [UCI ZIP](https://archive.ics.uci.edu/static/public/352/online+retail.zip) as `online-retail-cadence.zip` and [SNAP gzip](https://snap.stanford.edu/data/CollegeMsg.txt.gz) as `college-msg-cadence.gz` in the cache directory. The preparation command checks SHA-256, reduces each source to distinct timestamps per entity and writes Parquet files. Measurements used openpyxl 3.1.5.

```sh
python -m benchmarks.experiments.event_cadence.prepare /path/to/data
python -m benchmarks.experiments.event_cadence.replay --cache /path/to/data --out replay.jsonl
python -m benchmarks.experiments.event_cadence.report replay.jsonl
```

Measured implementation `f8eed0e`, preregistration `9770dc9`. Linux cloud CPU, Intel Xeon Platinum 8573C, one logical CPU and one math-library thread. Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0 and psutil 7.2.2.
