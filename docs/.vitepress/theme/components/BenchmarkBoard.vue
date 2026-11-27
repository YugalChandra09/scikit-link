<script setup lang="ts">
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

const fmt = (v: number) => v.toFixed(Math.abs(v) < 10 ? 4 : 2)
const fmtTime = (s?: number | null) => (s == null ? '—' : s < 60 ? `${s.toFixed(1)} s` : `${(s / 60).toFixed(1)} min`)
</script>

<template>
  <div v-if="benchmarks.length" class="boards">
    <section v-for="b in benchmarks" :key="b.dataset.name + b.dataset.task" class="board">
      <header>
        <div>
          <p class="kicker">{{ b.dataset.task }}</p>
          <h3>{{ b.dataset.display_name ?? b.dataset.name }}</h3>
        </div>
        <ul class="facts">
          <li><b>{{ b.dataset.tables.length }}</b> tables</li>
          <li v-if="b.dataset.n_entities"><b>{{ b.dataset.n_entities.toLocaleString('en-US') }}</b> entities</li>
          <li><b>{{ metricLabel[b.metric.name] ?? b.metric.name }}</b> {{ b.metric.higher_is_better ? 'higher' : 'lower' }} is better</li>
          <li>{{ b.protocol.split }} split</li>
        </ul>
      </header>
      <ol class="bars">
        <li v-for="r in sorted(b)" :key="r.method" :class="tone(b, r)">
          <span class="name">
            {{ r.label ?? r.method }}
            <small v-if="r.source === 'reported'" title="Reported in the reference, not run by us">reported</small>
          </span>
          <span class="track"><span class="fill" :style="{ width: scale(b)(r.score_mean) }"></span></span>
          <span class="score">{{ fmt(r.score_mean) }}<small v-if="r.score_std"> ± {{ fmt(r.score_std) }}</small></span>
          <span class="time">{{ fmtTime(r.fit_seconds) }}</span>
        </li>
      </ol>
      <footer>
        <span><i class="sw ours"></i>scikit-link</span>
        <span><i class="sw best"></i>best baseline</span>
        <span v-if="b.environment.date">Run {{ b.environment.date }}<template v-if="b.environment.sklink_version"> · scikit-link {{ b.environment.sklink_version }}</template></span>
      </footer>
    </section>
  </div>
  <div v-else class="empty">
    <span class="pulse" aria-hidden="true"></span>
    <div>
      <strong>Results are being prepared.</strong>
      <p>No numbers are published until they come from the reproducible runner in <code>benchmarks/</code>. The datasets and the protocol are below.</p>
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
.bars li {
  display: grid;
  grid-template-columns: minmax(10rem, 15rem) minmax(0, 1fr) 7.5rem 4.5rem;
  gap: .9rem;
  align-items: center;
  margin: 0;
  font-size: .84rem;
}
.bars li::before { display: none; }
.name { color: var(--vp-c-text-1); line-height: 1.3; }
.name small { margin-left: .3rem; padding: .05rem .35rem; border: 1px solid var(--vp-c-divider); border-radius: 4px; color: var(--vp-c-text-3); font: 500 .62rem/1.4 var(--vp-font-family-mono); text-transform: uppercase; }
.track { height: .8rem; border-radius: 999px; background: var(--vp-c-bg-soft); overflow: hidden; }
.fill { display: block; height: 100%; border-radius: 999px; background: color-mix(in srgb, var(--sl-ink) 30%, transparent); transition: width .6s ease; }
.best .fill { background: var(--sl-pattern); }
.ours .fill { background: var(--sl-sample); }
.ours .name { font-weight: 700; color: var(--sl-ink); }
.score { text-align: right; font: 600 .82rem/1 var(--vp-font-family-mono); font-variant-numeric: tabular-nums; color: var(--sl-ink); }
.score small { color: var(--vp-c-text-3); font-weight: 400; }
.time { text-align: right; color: var(--vp-c-text-3); font: .76rem/1 var(--vp-font-family-mono); }
footer { display: flex; flex-wrap: wrap; gap: 1rem; margin-top: 1.1rem; padding-top: .9rem; border-top: 1px solid var(--vp-c-divider); color: var(--vp-c-text-3); font-size: .75rem; }
.sw { display: inline-block; width: .7rem; height: .7rem; margin-right: .35rem; border-radius: 3px; vertical-align: -1px; }
.sw.ours { background: var(--sl-sample); }
.sw.best { background: var(--sl-pattern); }
.empty { display: flex; gap: 1rem; align-items: flex-start; margin: 2rem 0; padding: 1.3rem; border: 1px dashed var(--sl-sample); border-radius: 14px; background: color-mix(in srgb, var(--sl-sample) 5%, var(--vp-c-bg)); }
.empty strong { color: var(--sl-ink); }
.empty p { margin: .3rem 0 0; color: var(--vp-c-text-2); font-size: .9rem; }
.pulse { flex: none; width: .7rem; height: .7rem; margin-top: .4rem; border-radius: 50%; background: var(--sl-sample); animation: pulse 2.4s ease-out infinite; }
@keyframes pulse { 0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--sl-sample) 55%, transparent); } 70%, 100% { box-shadow: 0 0 0 .55rem transparent; } }
@media (prefers-reduced-motion: reduce) { .pulse { animation: none; } }
@media (max-width: 640px) {
  .bars li { grid-template-columns: minmax(0, 1fr) auto; gap: .3rem .8rem; }
  .name { grid-column: 1 / -1; }
  .time { display: none; }
}
</style>
