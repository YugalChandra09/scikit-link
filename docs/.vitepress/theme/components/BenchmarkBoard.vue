<script setup lang="ts">
import { reactive } from 'vue'
import { data as benchmarks, type Benchmark, type BenchmarkResult } from '../benchmarks.data'

const metricLabel: Record<string, string> = {
  roc_auc: 'ROC AUC',
  average_precision: 'Average precision',
  rmse: 'RMSE',
  mae: 'MAE',
}

function sorted(b: Benchmark) {
  const sign = b.metric.higher_is_better ? -1 : 1
  return [...b.results].sort((x, y) => sign * (x.score_mean - y.score_mean))
}

// Bars start at the worst score minus a margin, so differences of a few points are visible.
function scale(b: Benchmark) {
  const scores = b.results.map((r) => r.score_mean)
  const lo = Math.min(...scores)
  const hi = Math.max(...scores)
  const pad = (hi - lo) * 0.25 || Math.abs(hi) * 0.05 || 1
  const min = lo - pad
  const max = hi + pad / 4
  return (v: number) => {
    const t = (v - min) / (max - min)
    return `${Math.max(4, Math.min(100, (b.metric.higher_is_better ? t : 1 - t + 0.05) * 100))}%`
  }
}

function bestBaseline(b: Benchmark) {
  const others = sorted(b).filter((r) => r.family !== 'sklink')
  return others[0]?.method
}

const tone = (b: Benchmark, r: BenchmarkResult) =>
  r.family === 'sklink' ? 'ours' : r.method === bestBaseline(b) ? 'best' : 'other'

// Labels from the harness start with "sklink"; the color already says it.
const name = (r: BenchmarkResult) =>
  (r.label ?? r.method).replace(/^sklink[\s_]+/, '').replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase())
// ROC AUC and average precision in percent, as in the reference table below.
const percent = (b: Benchmark) => ['roc_auc', 'average_precision'].includes(b.metric.name)
const fmt = (b: Benchmark, v: number) => (percent(b) ? (v * 100).toFixed(2) : v.toFixed(Math.abs(v) < 10 ? 4 : 2))
// Each board shows the train regime unless the reader switches to train + val.
const refit = reactive<Record<string, boolean>>({})
const id = (b: Benchmark) => `${b.dataset.name}/${b.dataset.task}`
const view = (b: Benchmark) => (refit[id(b)] && b.trainVal ? b.trainVal : b)

const notes = (b: Benchmark) => {
  const n = b.protocol.notes
  return n == null ? [] : Array.isArray(n) ? n : [n]
}
const fmtTime = (s?: number | null) => (s == null ? 'n/a' : s < 0.05 ? '< 0.1 s' : s < 60 ? `${s.toFixed(1)} s` : `${(s / 60).toFixed(1)} min`)
</script>

<template>
  <div v-if="benchmarks.length" class="boards">
    <section v-for="b0 in benchmarks" :key="b0.dataset.name + b0.dataset.task" class="board">
      <template v-for="b in [view(b0)]" :key="id(b0)">
      <header>
        <div>
          <p class="kicker">{{ b.dataset.task }}</p>
          <h3>{{ b.dataset.display_name ?? b.dataset.name }}</h3>
        </div>
        <ul class="facts">
          <li><b>{{ b.dataset.tables.length }}</b> tables</li>
          <li v-if="b.dataset.n_entities"><b>{{ b.dataset.n_entities.toLocaleString('en-US') }}</b> entities</li>
          <li v-if="b.dataset.n_samples && b.dataset.n_samples !== b.dataset.n_entities"><b>{{ b.dataset.n_samples.toLocaleString('en-US') }}</b> samples</li>
          <li><b>{{ metricLabel[b.metric.name] ?? b.metric.name }}</b> {{ b.metric.higher_is_better ? 'higher' : 'lower' }} is better</li>
          <li>{{ b.protocol.split }} split</li>
        </ul>
      </header>
      <div v-if="b0.trainVal" class="regime" role="group" :aria-label="'Final fit for ' + b0.dataset.task">
        <button type="button" :aria-pressed="!refit[id(b0)]" @click="refit[id(b0)] = false">Fitted on train</button>
        <button type="button" :aria-pressed="!!refit[id(b0)]" @click="refit[id(b0)] = true">Refitted on train + val</button>
        <span>{{ refit[id(b0)] ? 'Settings chosen on val, then refitted on every row before the test period. Published scores are left out: they train on train only.' : 'Fitted on train, as the published RelBench scores are.' }}</span>
      </div>
      <div class="legend-row" aria-hidden="true"><span>Method</span><span></span><span>{{ metricLabel[b.metric.name] ?? b.metric.name }}{{ percent(b) ? ' (%)' : '' }}</span><span>Fit time</span></div>
      <ol class="bars">
        <li v-for="r in sorted(b)" :key="r.method" :class="tone(b, r)">
          <span class="name">
            {{ name(r) }}
            <small v-if="r.source === 'reported'" :title="r.reference ?? 'Reported in the reference, not run by us'">reported</small>
          </span>
          <span class="track"><span class="fill" :style="{ width: scale(b)(r.score_mean) }"></span></span>
          <span class="score">{{ fmt(b, r.score_mean) }}<small v-if="r.score_std"> ± {{ fmt(b, r.score_std) }}</small></span>
          <span class="time">{{ r.source === 'reported' ? '' : fmtTime(r.fit_seconds) }}</span>
        </li>
      </ol>
      <details v-if="notes(b).length" class="notes">
        <summary>How this run was made</summary>
        <ul>
          <li v-for="(n, i) in notes(b)" :key="i">{{ n }}</li>
        </ul>
      </details>
      <footer>
        <span><i class="sw ours"></i>scikit-link</span>
        <span><i class="sw best"></i>best other method</span>
        <span v-if="b.environment.date">Our runs: {{ b.environment.date.slice(0, 10) }}<template v-if="b.environment.sklink_version"> · scikit-link {{ b.environment.sklink_version }}</template></span>
      </footer>
      </template>
    </section>
  </div>
  <div v-else class="empty">
    <span class="pulse" aria-hidden="true"></span>
    <div>
      <strong>No benchmark runs published yet.</strong>
      <p>This board reads the result files from <code>benchmarks/results/</code>.</p>
    </div>
  </div>
</template>

<style scoped>
.boards { display: grid; gap: 1.5rem; margin: 2rem 0; }
.board { padding: 1.3rem; border: 1px solid var(--vp-c-divider); border-radius: 14px; background: var(--vp-c-bg); }
header { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 1rem; margin-bottom: 1.2rem; }
.kicker { margin: 0; color: var(--sl-sample); font: 600 .7rem/1 var(--vp-font-family-mono); letter-spacing: .07em; text-transform: uppercase; }
h3 { margin: .35rem 0 0 !important; padding: 0 !important; border: 0 !important; font: 400 1.7rem/1.1 var(--sl-display) !important; color: var(--sl-ink); }
.facts { display: flex; flex-wrap: wrap; gap: .4rem; margin: 0; padding: 0; list-style: none; align-self: flex-start; }
.facts li { margin: 0; padding: .25rem .6rem; border-radius: 999px; background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font-size: .74rem; }
.facts li::before { display: none; }
.facts b { color: var(--sl-ink); }
.bars { margin: 0; padding: 0; list-style: none; display: grid; gap: .55rem; }
.legend-row, .bars li {
  display: grid;
  grid-template-columns: minmax(10rem, 15rem) minmax(0, 1fr) 7.5rem 4.5rem;
  gap: .9rem;
  align-items: center;
  margin: 0;
  font-size: .84rem;
}
.bars li::before { display: none; }
.legend-row { margin-bottom: .5rem; color: var(--vp-c-text-3); font: 600 .66rem/1 var(--vp-font-family-mono); letter-spacing: .05em; text-transform: uppercase; }
.legend-row span:nth-child(n + 3) { text-align: right; }
.name { color: var(--vp-c-text-1); line-height: 1.3; }
.name small { margin-left: .3rem; padding: .05rem .35rem; border: 1px solid var(--vp-c-divider); border-radius: 4px; color: var(--vp-c-text-3); font: 500 .62rem/1.4 var(--vp-font-family-mono); text-transform: uppercase; }
.track { height: .8rem; border-radius: 999px; background: var(--vp-c-bg-soft); overflow: hidden; }
.fill { display: block; height: 100%; border-radius: 999px; background: color-mix(in srgb, var(--sl-ink) 30%, transparent); transition: width .6s ease; }
.best .fill { background: var(--sl-pattern-soft); }
.ours .fill { background: var(--sl-sample); }
.ours .name { font-weight: 700; color: var(--sl-ink); }
.score { text-align: right; font: 600 .82rem/1 var(--vp-font-family-mono); font-variant-numeric: tabular-nums; color: var(--sl-ink); }
.score small { color: var(--vp-c-text-3); font-weight: 400; }
.time { text-align: right; color: var(--vp-c-text-3); font: .76rem/1 var(--vp-font-family-mono); }
footer { display: flex; flex-wrap: wrap; gap: 1rem; margin-top: 1.1rem; padding-top: .9rem; border-top: 1px solid var(--vp-c-divider); color: var(--vp-c-text-3); font-size: .75rem; }
.regime { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem .6rem; margin: -.3rem 0 1.1rem; font-size: .78rem; color: var(--vp-c-text-2); }
.regime button { padding: .3rem .7rem; border: 1px solid var(--vp-c-divider); border-radius: 999px; background: var(--vp-c-bg); color: var(--vp-c-text-2); font: inherit; font-weight: 600; cursor: pointer; }
.regime button[aria-pressed='true'] { border-color: var(--sl-ink); background: var(--sl-ink); color: var(--vp-c-bg); }
.regime button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.regime span { flex: 1 1 16rem; }
.notes { margin-top: 1rem; font-size: .8rem; color: var(--vp-c-text-2); }
.notes summary { cursor: pointer; color: var(--vp-c-text-1); font-weight: 600; }
.notes ul { margin: .6rem 0 0; padding-left: 1.1rem; }
.notes li { margin: .3rem 0; line-height: 1.5; }
.sw { display: inline-block; width: .7rem; height: .7rem; margin-right: .35rem; border-radius: 3px; vertical-align: -1px; }
.sw.ours { background: var(--sl-sample); }
.sw.best { background: var(--sl-pattern-soft); }
.empty { display: flex; gap: 1rem; align-items: flex-start; margin: 2rem 0; padding: 1.3rem; border: 1px dashed var(--sl-sample); border-radius: 14px; background: color-mix(in srgb, var(--sl-sample) 5%, var(--vp-c-bg)); }
.empty strong { color: var(--sl-ink); }
.empty p { margin: .3rem 0 0; color: var(--vp-c-text-2); font-size: .9rem; }
.pulse { flex: none; width: .7rem; height: .7rem; margin-top: .4rem; border-radius: 50%; background: var(--sl-sample); }
@media (max-width: 640px) {
  .bars li { grid-template-columns: minmax(0, 1fr) auto; gap: .3rem .8rem; }
  .legend-row { display: none; }
  .name { grid-column: 1 / -1; }
  .time { display: none; }
}
</style>
