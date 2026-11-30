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
