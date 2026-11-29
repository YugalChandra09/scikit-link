# Grouped sample standard deviation at extreme scales

## Protocol before evaluation

Review of PR #15 identified finite inputs whose differences or squared
differences overflow at 1e308 and 1e155, or underflow at 1e-200. Compare
f73b0f8 with a group-local power-of-two scaling fallback. Use the same
sample denominator, sorted group traversal, missing rules and sklearn
interface. The ordinary path must preserve the preceding PR's results.

Require agreement with statistics.stdev at relative tolerance 1e-12,
zero absolute tolerance for normal outputs and at most one float64 ulp for
subnormal outputs. Include mixed scales in one query, opposite signs, a
narrow spread around a large shared origin, and truly unrepresentable
results. Keep the three previous numerical-accuracy seeds as regression
checks. Freeze the implementation before measuring new synthetic seeds
37171, 37172 and 37173. Use the existing wide classification and temporal
history regression cases, their established entity splits, catalogs and
100-tree single-thread LightGBM learner. For each case and seed run each
revision twice in fresh processes on one pinned core with reversed order.
Require identical ordinary features, predictions and scores. Flag a median
paired fit + predict slowdown above 15% per family, unchanged from the
original protocol. Report phase timings and absolute sampled peak RSS.
Use separate std-only transforms for ordinary and mixed extreme groups to
describe the isolated cost. Do not select variants from these results.

## First candidate and follow-up protocol

The eager per-group magnitude scan at 02854fb corrected every extreme group,
but missed the wide-family runtime criterion (+15.41% median). The historical
and mixed results remain in [all 48 observations](extreme-eager.jsonl).
The wide learner timing also increased despite identical training matrices.
No cause for that timing variation was established.

For a second implementation, try the usual centered reduction first. Inspect
group scales only on a floating-point range error or a sum of squares that
has already saturated. The motivation is to avoid a per-row magnitude array
and a per-group maximum on ordinary inputs. Compare against the same f73b0f8
revision on new population seeds 48781, 48782 and 48783. Reuse all four cases,
two reversed-order repetitions, CPU affinity, numerical tolerances and the
15% per-family runtime criterion above. Keep the earlier run in the record.

## Results on the new seeds

The deferred fallback at 203e854 passed the original 15% runtime bound in
both full-catalog controls. Every training feature, prediction, score and
split digest matched the previous PR. Mean ± population SD over three
seeds was 0.81527 ± 0.00796 AP on wide classification and
0.43466 ± 0.00511 RMSE on temporal regression.

Medians below are previous PR → deferred fallback, in milliseconds and MiB.
The last column uses paired changes across six observations per family.
The range is the smallest to largest of those six changes. Fit includes
building the training features and fitting the learner. Predict includes
building the query features.

| Full catalog | Features | Fit | Predict | Peak phase RSS | Paired fit + predict (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wide | 90.89 → 92.73 | 252.80 → 249.85 | 40.67 → 39.68 | 247.34 → 247.11 | −2.41% (−22.35%, +1.15%) |
| History | 176.40 → 174.83 | 767.55 → 777.14 | 74.13 → 74.70 | 315.28 → 315.41 | +1.59% (−6.04%, +15.77%) |

| Std-only group scales | Catalog fit | Transform | Peak transform RSS | RSS increase above entry | Paired transform change (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 24.26 → 22.48 | 64.00 → 49.89 | 250.72 → 250.28 | 20.08 → 20.08 | −7.84% (−57.97%, +33.60%) |
| Mixed | 24.63 → 24.69 | 53.94 → 84.32 | 250.74 → 254.38 | 20.02 → 24.02 | +29.03% (+16.12%, +72.86%) |

In the mixed case the old code missed the tolerance for all 12,288 extreme
groups over three seeds. The final code matched the oracle for all 13,056
checked groups, including the 768 ordinary controls. All remaining ordinary
feature values had identical digests across variants. The exceptional
transform pays for a second reduction and a temporary copy of the values.
Across the six pairs it consistently took longer. The noisy ordinary
timings do not establish a speedup. [All 48 final observations](extreme-deferred.jsonl)

In the 12 previously recorded offset/seed/task combinations, feature and
prediction digests, scores and oracle errors matched the original centered
implementation. Replays of all 25 PKDD99 folds and both MovieLens tasks at
all four forecast origins also matched its prediction digests and scores.

## Scope and reproduction

The public integration test `test_sample_std_with_mixed_float64_scales`
covers opposite-sign inputs near the maximum, overflow in the accumulated
sum of finite squares, differences that round away on squaring, and a
subnormal result. It also checks adjacent readings near 1e308, an ordinary
group at a large common offset, missing and singleton groups, repeated
queries, and a true standard deviation larger than float64 can hold.

For a diagnostic spanning binary64 exponents, use every integer exponent
from −1074 through 1023. For each, set x = 2^exponent and z = nextafter(x, 0).
Compare groups [x,z,z], [−x,0,x] and [x,0,z,−z] to Python statistics.stdev.
Also include [−M,0,M] for M = the largest finite float64, and
[−1e308,1e−300,1e308]. All 6,296 groups agreed within the stated tolerance
on the final implementation. The first extra group returned exactly M.

Each std-only workload uses 65,536 entities and eight measurements per
entity. The mixed case scales every sixteenth group using random binary
exponents drawn from −1060, −800, −540, 516, 800 and 1023. The checker
independently evaluates every extreme group and 256 ordinary groups per
seed. Ordinary-only transforms use the identical generator without scaling.
The feature and model checks use the CPU, dependencies, thread limits and
phase RSS sampler from the [original experiment](README.md#reproduction).
RSS is absolute process RSS sampled every 5 ms, a lower bound on short-lived
peaks. Other work on the shared cloud machine can affect wall times.

From the root of this branch, with its locked benchmark dependencies installed:

```sh
git worktree add --detach ../std-before-scales f73b0f8
git worktree add --detach ../std-after-scales 203e854
taskset -c 2 .venv/bin/python -m benchmarks.experiments.stable_std.replay ../std-before-scales ../std-after-scales ../extreme-final.jsonl --extreme-scales --seeds 48781 48782 48783
.venv/bin/python -m benchmarks.experiments.stable_std.check ../extreme-final.jsonl --extreme-scales
```

Repeat with candidate 02854fb and seeds 37171, 37172 and 37173 to recreate
the first evaluation. The checker flags the recorded wide-family timings for
that version. Repetitions measure timing variability and do not add new
observations for predictive quality.
