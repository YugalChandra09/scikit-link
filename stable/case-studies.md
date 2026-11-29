---
url: /stable/case-studies.md
description: >-
  End-to-end scikit-link projects on related tables: churn prediction,
  scikit-learn ensembles and thresholds, forecasts with intervals, segments and
  anomalies.
---

# Case studies {#case-studies}

**Each case study solves one realistic problem from raw tables to a
decision, and combines several parts of scikit-link and scikit-learn on the
way.** They assume you know the basics from the [tutorials](../tutorials/);
every example runs as written and prints the output shown.

| Case study | Domain | What it combines |
| --- | --- | --- |
| [Churn from usage and support tickets](./subscription-churn) | Subscription app | Your own tables, monthly cutoffs, a searched featurizer pipeline and relational boosting compared by date, a held-out period, explanations, detach and rebind |
| [Relational models in the scikit-learn toolbox](./scikit-learn-toolbox) | Sales | `VotingClassifier` over a featurizer pipeline and relational boosting, `FrozenEstimator` and `TunedThresholdClassifierCV` for a cost-based decision |
| [Machine condition with prediction intervals](./machine-condition-intervals) | Maintenance | Sensor readings and repair logs, quantile boosting, coverage on later months and conformal calibration |
| [Segment accounts and flag unusual ones](./segment-and-flag-accounts) | Banking | Transactions and merchants, a clustering tree whose segments are rules, k-means for comparison, an isolation forest review list |

For short answers to one task, see the [cookbook](../cookbook/); to tune a
model, see [where to start](../guides/tuning).
