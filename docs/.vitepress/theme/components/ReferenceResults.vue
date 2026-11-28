<script setup lang="ts">
// Published results on RelBench, copied from the papers and cited. They are the
// bar scikit-link has to clear. The scikit-link column stays empty until the
// reproducible runner in benchmarks/ produces a number: nothing is estimated.
type Row = {
  dataset: string
  task: string
  tables: number
  lightgbm: number
  rdl: number
  relgnn?: number
}

const sources = {
  relbench: 'https://arxiv.org/abs/2407.20060',
  relgnn: 'https://arxiv.org/abs/2502.06784',
}

const classification: Row[] = [
  { dataset: 'rel-f1', task: 'driver-dnf', tables: 9, lightgbm: 68.56, rdl: 72.62, relgnn: 75.29 },
  { dataset: 'rel-f1', task: 'driver-top3', tables: 9, lightgbm: 73.92, rdl: 75.54, relgnn: 85.69 },
  { dataset: 'rel-amazon', task: 'user-churn', tables: 3, lightgbm: 52.22, rdl: 70.42, relgnn: 70.99 },
  { dataset: 'rel-hm', task: 'user-churn', tables: 3, lightgbm: 55.21, rdl: 69.88, relgnn: 70.93 },
  { dataset: 'rel-stack', task: 'user-engagement', tables: 7, lightgbm: 63.39, rdl: 90.59, relgnn: 90.75 },
  { dataset: 'rel-avito', task: 'user-clicks', tables: 8, lightgbm: 53.6, rdl: 65.9, relgnn: 68.23 },
  { dataset: 'rel-avito', task: 'user-visits', tables: 8, lightgbm: 53.05, rdl: 66.2, relgnn: 66.18 },
]

const regression: Row[] = [
  { dataset: 'rel-f1', task: 'driver-position', tables: 9, lightgbm: 4.17, rdl: 4.022 },
  { dataset: 'rel-hm', task: 'item-sales', tables: 3, lightgbm: 0.076, rdl: 0.056 },
  { dataset: 'rel-amazon', task: 'user-ltv', tables: 3, lightgbm: 16.783, rdl: 14.313 },
]

const best = (r: Row, higher: boolean) => {
  const v = [r.lightgbm, r.rdl, r.relgnn].filter((x): x is number => x != null)
  return higher ? Math.max(...v) : Math.min(...v)
}
const groups = [
  { title: 'Classification', metric: 'ROC AUC (%)', note: 'higher is better', higher: true, rows: classification, digits: 2 },
  { title: 'Regression', metric: 'MAE', note: 'lower is better', higher: false, rows: regression, digits: 3 },
]
</script>

<template>
  <figure class="reference">
    <div v-for="g in groups" :key="g.title" class="group">
      <p class="caption"><b>{{ g.title }}</b> · {{ g.metric }}, test split, {{ g.note }}</p>
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>Dataset</th>
              <th>Task</th>
              <th class="n">Tables</th>
              <th class="n">LightGBM<small>entity table only</small></th>
              <th class="n">RDL<small>graph neural network</small></th>
              <th v-if="g.higher" class="n">RelGNN<small>graph neural network</small></th>
              <th class="n ours">scikit-link<small>featurizer + GBDT</small></th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in g.rows" :key="r.dataset + r.task">
              <td><code>{{ r.dataset }}</code></td>
              <td>{{ r.task }}</td>
              <td class="n">{{ r.tables }}</td>
              <td class="n" :class="{ top: r.lightgbm === best(r, g.higher) }">{{ r.lightgbm.toFixed(g.digits) }}</td>
              <td class="n" :class="{ top: r.rdl === best(r, g.higher) }">{{ r.rdl.toFixed(g.digits) }}</td>
              <td v-if="g.higher" class="n" :class="{ top: r.relgnn === best(r, g.higher) }">{{ r.relgnn?.toFixed(g.digits) ?? 'n/a' }}</td>
              <td class="n ours"><span class="pending">pending</span></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    <figcaption>
      Published numbers, not run by us: LightGBM and RDL from
      <a :href="sources.relbench">RelBench (Robinson et al., 2024)</a>, tables 3 and 4;
      RelGNN from <a :href="sources.relgnn">Chen et al., 2025</a>, table 1.
      The best published score in each row is highlighted. The scikit-link column comes from the
      reproducible runner on the same official splits; a pending cell has no published run yet.
    </figcaption>
  </figure>
</template>

<style scoped>
.reference { margin: 1.5rem 0 2.5rem; }
.group + .group { margin-top: 1.6rem; }
.caption { margin: 0 0 .6rem !important; color: var(--vp-c-text-2); font-size: .84rem; }
.caption b { color: var(--sl-ink); font: 400 1.25rem/1 var(--sl-display); margin-right: .2rem; }
.scroll { overflow-x: auto; border: 1px solid var(--vp-c-divider); border-radius: 12px; }
table { display: table !important; width: 100%; margin: 0 !important; border-collapse: collapse; font-size: .84rem; }
th, td { padding: .6rem .8rem !important; border: 0 !important; border-bottom: 1px solid var(--vp-c-divider) !important; text-align: left; white-space: nowrap; }
tr { background: none !important; }
tbody tr:last-child td { border-bottom: 0 !important; }
th { background: var(--vp-c-bg-alt) !important; color: var(--sl-ink); font-weight: 600; vertical-align: bottom; }
th small { display: block; margin-top: .15rem; color: var(--vp-c-text-3); font: 500 .64rem/1.2 var(--vp-font-family-mono); }
td code { padding: 0 !important; background: none !important; color: var(--sl-ink) !important; font-size: .8rem !important; }
.n { text-align: right; font-variant-numeric: tabular-nums; }
td.n { font-family: var(--vp-font-family-mono); font-size: .8rem; color: var(--vp-c-text-2); }
td.top { background: color-mix(in srgb, var(--sl-pattern) 14%, transparent); color: var(--sl-ink); font-weight: 600; }
th.ours { color: var(--sl-sample); box-shadow: inset 0 3px var(--sl-sample); }
td.ours { border-left: 1px dashed var(--vp-c-divider) !important; }
.pending { padding: .12rem .45rem; border: 1px dashed var(--sl-sample); border-radius: 999px; color: var(--sl-sample); font: 600 .66rem/1.4 var(--vp-font-family-mono); text-transform: uppercase; letter-spacing: .05em; }
figcaption { margin-top: .9rem; color: var(--vp-c-text-2); font-size: .82rem; line-height: 1.55; }
</style>
