<script setup lang="ts">
const milestones = [
  {
    phase: 'First release',
    status: 'Released',
    title: 'Relational features, trees, forests and boosting',
    items: [
      'sklink.Database: tables, keys and relationships',
      'RelationalFeaturizer for any scikit-learn estimator',
      'Relational decision trees, classification and regression',
      'Relational random forests, classification and regression',
      'Relational gradient boosting, with early stopping and quantile loss',
      'Relational k-means and clustering trees',
      'Relational isolation forest for unusual entities',
      'Leakage-safe fitting, optional dates and TemporalCutoffSplit',
      'Text and JSON export, per-sample explanations',
      'Figures of schemas, trees, forests and predictions',
      'Synthetic datasets with a known rule',
    ],
  },
  {
    phase: 'Next',
    status: 'Planned',
    title: 'Benchmarks',
    items: ['Runs on every supported RelBench task', 'Submissions to the RelBench leaderboard'],
  },
]
</script>

<template>
  <ol class="timeline">
    <li v-for="(m, i) in milestones" :key="m.phase" :class="{ current: i === 0 }">
      <span class="dot" aria-hidden="true"></span>
      <div class="head">
        <span class="version">{{ m.phase }}</span>
        <span class="status">{{ m.status }}</span>
      </div>
      <h2>{{ m.title }}</h2>
      <ul class="items">
        <li v-for="item in m.items" :key="item">{{ item }}</li>
      </ul>
    </li>
  </ol>
</template>

<style scoped>
.timeline { position: relative; margin: 2rem 0; padding: 0 0 0 2rem; list-style: none; }
.timeline::before { content: ''; position: absolute; top: .4rem; bottom: .4rem; left: .45rem; border-left: 1.5px dashed var(--vp-c-divider); }
.timeline > li { position: relative; margin: 0 0 1.4rem; padding: 1.2rem 1.3rem; border: 1px solid var(--vp-c-divider); border-radius: 14px; background: var(--vp-c-bg); }
.timeline > li.current { border-color: var(--sl-sample); }
.dot { position: absolute; left: -1.95rem; top: 1.45rem; width: .95rem; height: .95rem; border-radius: 50%; background: var(--vp-c-bg); border: 2px solid var(--vp-c-text-3); }
.current .dot { border-color: var(--sl-sample); background: var(--sl-sample); }
.head { display: flex; gap: .6rem; align-items: center; }
.version { font: 700 .74rem/1 var(--vp-font-family-mono); letter-spacing: .06em; text-transform: uppercase; color: var(--sl-ink); }
.status { padding: .22rem .55rem; border-radius: 999px; background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font-size: .7rem; font-weight: 600; }
.current .status { background: color-mix(in srgb, var(--sl-sample) 16%, transparent); color: var(--sl-sample); }
h2 { margin: .7rem 0 .6rem !important; padding: 0 !important; border: 0 !important; font: 400 1.6rem/1.15 var(--sl-display) !important; color: var(--sl-ink); }
.items { margin: 0; padding: 0; list-style: none; display: grid; grid-template-columns: repeat(auto-fill, minmax(15rem, 1fr)); gap: .4rem 1.2rem; }
.items li { position: relative; margin: 0; padding-left: 1.1rem; color: var(--vp-c-text-2); font-size: .88rem; line-height: 1.5; }
.items li::before { content: ''; position: absolute; left: 0; top: .55em; width: .4rem; height: .4rem; border-radius: 2px; background: var(--sl-pattern); }
</style>
