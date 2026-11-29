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
