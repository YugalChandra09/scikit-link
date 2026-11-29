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
