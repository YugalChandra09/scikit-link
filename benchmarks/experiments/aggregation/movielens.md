# Independent temporal validation on MovieLens 100K

## Protocol fixed before examining outcome values

Compare the fetched main containing PR #9 (149b689) with its conflict-free
combined tree with 8d618be (b8f59840fff28e740c185c5cf18892e6fdc7b50d).
Evaluate both with the default catalog, and the combined tree with the
previously evaluated optional 90-day window. The estimator and defaults are
frozen. Use all 100,000 GroupLens MovieLens 100K rating records, downloaded
from the publisher, archive SHA-256
`50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`.
Do not use demographics, raw IDs as covariates, or the provided random folds.

At midnight UTC on 1998-02-01, 1998-02-15, 1998-03-01 and 1998-03-15,
predict the first rating a previously observed film receives in the following
14 days, conditional on receiving one. Break simultaneous target events by
ascending reviewer ID. Regression predicts its star rating (RMSE).
Classification predicts at most two stars (average precision, report its
prevalence). Train once per origin on all earlier non-overlapping 14-day
origins from 1997-10-12, with the same target and strict historical features.
Require every training label to be available before its evaluation origin.
Repeated films across time are intentional. Hold out the four evaluation
periods from design and parameter selection. The expanding training set may
use a previous period's labels once available. Feature inputs are the film's
historical rating values and event times, with one relationship from films to
ratings. At prediction time no information about the next reviewer is given.

Use LightGBM with 100 trees, seed 0, one CPU thread and no search, as in the
prior phase experiment. Compare a history-only reference using the film mean
(or low-rating rate) shrunk toward the global historical value with weight
10. The reference sees exactly the same historical ratings as the estimator.
Run two fresh processes per method, task and origin, reversing execution
order between repetitions. Pin the sequential experiment to one CPU.
Record train feature, learner fit and end-to-end prediction times and sampled
absolute peak RSS for each phase. Compute quality once per origin, average
origins equally and report dispersion across origins separately from repeat
timing; repetitions do not create new held-out labels.

Check split and label fingerprints, and equality of predictions between the
two default pipelines. Independently compare training features against
physical truncation of event history at each training origin, and prediction
features against truncation at each evaluation origin. Assert identical fitted
feature names and transformed values. Include an event exactly on the cutoff
in a perturbation test; appending it must have no effect, whereas changing a
visible historical rating must affect a feature. Run these checks outside the
timed observations. Publish only code, aggregate results and digests.

Dataset: F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens
Datasets: History and Context*. [Paper](https://doi.org/10.1145/2827872)
and [GroupLens download](https://grouplens.org/datasets/movielens/100k/).

## Results

The four evaluation periods contained 1,078, 1,151, 1,041 and 870 film-period
observations (4,140 total). Training sizes grew from 8,269 to 11,539.
Scores below average the four origins equally. Dispersion is the population
standard deviation across origins. Each method's two repetitions produced
identical scores and prediction hashes. Each base/candidate pair had identical
training matrices and prediction hashes, for all eight task/origin combinations.

| Task | Main at PR #9 | Combined tree | Combined + 90 days | Historical reference |
| --- | ---: | ---: | ---: | ---: |
| Low next rating, average precision ↑ | 0.3194 ± 0.0307 | 0.3194 ± 0.0307 | 0.3212 ± 0.0442 | **0.3926 ± 0.0659** |
| Next rating in stars, RMSE ↓ | 1.1353 ± 0.0858 | 1.1353 ± 0.0858 | 1.1282 ± 0.0876 | **1.0558 ± 0.0903** |

| Origin (1998) | Low-rating fraction | AP main / window / reference | RMSE main / window / reference |
| --- | ---: | --- | --- |
| Feb 1 | 0.2514 | 0.3406 / 0.3643 / 0.4529 | 1.2333 / 1.2234 / 1.0863 |
| Feb 15 | 0.1998 | 0.3250 / 0.3143 / 0.4164 | 1.0469 / 1.0400 / 0.9396 |
| Mar 1 | 0.2469 | 0.3444 / 0.3543 / 0.4199 | 1.0533 / 1.0415 / 1.0133 |
| Mar 15 | 0.1931 | 0.2678 / 0.2517 / 0.2812 | 1.2079 / 1.2080 / 1.1838 |

Each timing row gives mean ± population SD across eight fresh processes
(four origins, two repeats). Fit sums timed training feature construction and
learner fit. Prediction includes query transform and learner prediction.
Absolute RSS is the maximum of the three phase peaks sampled at 5 ms. Input
loading, label generation, and creation of the Database handle precede the
timers. The reference computes its historical statistics at prediction time.
The raw file includes the separate absolute and incremental RSS for each phase.

| Task | Version | Features (ms) | Learner (ms) | Fit (ms) | Predict (ms) | RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Classification | Main | 234.5 ± 36.1 | 126.0 ± 7.1 | 360.6 ± 42.7 | 35.0 ± 4.5 | 246.6 ± 5.7 |
| | Combined | 127.2 ± 17.2 | 129.8 ± 11.5 | 256.9 ± 18.4 | 18.6 ± 1.7 | 245.4 ± 8.9 |
| | Combined + 90 days | 151.3 ± 22.8 | 168.2 ± 10.5 | 319.5 ± 23.3 | 21.4 ± 0.7 | 245.3 ± 9.3 |
| | Historical reference | — | — | — | 5.3 ± 0.4 | 204.0 ± 0.9 |
| Regression | Main | 247.9 ± 41.9 | 151.0 ± 100.6 | 398.9 ± 127.2 | 33.0 ± 1.2 | 247.2 ± 5.7 |
| | Combined | 118.9 ± 23.5 | 112.4 ± 11.3 | 231.3 ± 33.1 | 18.2 ± 1.5 | 244.9 ± 9.4 |
| | Combined + 90 days | 142.5 ± 18.9 | 153.8 ± 6.9 | 296.3 ± 23.0 | 21.9 ± 1.5 | 245.7 ± 9.0 |
| | Historical reference | — | — | — | 4.9 ± 0.3 | 204.3 ± 0.5 |

Fit and prediction improved in all 16 paired observations. Regression learner
time was especially variable with identical input. The median absolute
difference in fit time between repeats was 49.6 ms on main and 8.3 ms on
combined for regression, and 25.0 ms and 13.0 ms for classification. Paired
RSS changes ranged from −7.0 to +3.7 MiB. This experiment supports faster
historical feature evaluation in this one-hop workload. Its RSS savings
are small and inconsistent. The historical reference won every origin on
both metrics. The extra window won two classification origins and three
regression origins, while requiring more feature and learner time. Defaults
were frozen throughout.

MovieLens matrix-completion results typically ask for a rating conditional
on the identities of both the reviewer and movie. Here the future reviewer
is unknown, and labels exist only for films that receive another rating. The
scores apply to returning films in these four time periods and exclude cold
starts and silent films. No recommender leaderboard or RelBench score uses
this protocol, so these numbers do not establish state of the art.

## Reproduction

Use the locked Python 3.12 environment, CPU and library versions recorded in
the [aggregation report](README.md#reproduce). This run pinned the sequential
runner to CPU 1 on the same Xeon 8573C Linux machine and used one learner and
BLAS thread. All methods read the same verified public archive. The publisher's
archive and individual records stay outside the repository. The script writes
only scalar measurements and hashes.

Prepare the independent source trees from the root of the experiment branch.
The second checkout materializes the computed integration tree in its index
and worktree. Both branch tips remain intact.

```sh
git worktree add --detach ../main-pr9 149b689
git worktree add --detach ../combined-pr9 8d618be
git merge-tree --write-tree 149b689 8d618be
git -C ../combined-pr9 read-tree --reset -u b8f59840fff28e740c185c5cf18892e6fdc7b50d
curl -fLsS https://files.grouplens.org/datasets/movielens/ml-100k.zip -o ../ml-100k.zip
taskset -c 1 .venv/bin/python -m benchmarks.experiments.aggregation.replay_movielens ../ml-100k.zip ../main-pr9 ../combined-pr9 ../timings.jsonl
taskset -c 1 .venv/bin/python -m benchmarks.experiments.aggregation.replay_movielens ../ml-100k.zip ../main-pr9 ../combined-pr9 ../audit.jsonl --audit
```

Each record identifies its estimator source tree. The audit runs independently
of the timed processes. For every training origin and held-out origin it
refits the catalog against a separate physical snapshot, then compares feature
names and every query's entire output, including missing values. It also
appends a rating exactly on the cutoff, moves it one second earlier as a
positive control, and reassigns it to another film. Only the visible rating
on the queried film may change its features. The database retains all film
keys to satisfy referential integrity. These opaque IDs never reach the
learner. The same feature matrices serve both supervised tasks, so the audit
runs once per estimator variant and origin.

[64 paired-workload observations](movielens-runs.jsonl) ·
[12 leakage audits](movielens-audit.jsonl)

## Integration checks

The isolated combined tree passed the complete pytest suite on Python 3.12
with three workers (1,666 passed, eight skipped, eight expected failures).
The skips cover the scikit-learn 1.8 fallback and optional Playwright, Rich,
SHAP, skrub and skops integrations. These libraries and the full cross-platform
CI matrix were outside this CPU run. Ruff and mypy passed for the experiment.
A fresh replay from the final script reproduced the first classification
candidate's stored score, source-tree hash, split, feature and prediction
digests. The verification function also checked all 64 recorded observations
and all 12 leakage-audit records.
