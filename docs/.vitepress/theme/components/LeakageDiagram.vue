<script setup lang="ts">
// Two ways to compute a relational feature in cross-validation.
const customers = ['c01', 'c02', 'c03', 'c04', 'c05', 'c06']
const test = new Set(['c05', 'c06'])
</script>

<template>
  <figure class="leakage">
    <div class="panels">
      <section class="panel bad">
        <h3><span class="badge">✕</span> Feature catalog fitted before splitting</h3>
        <div class="rows">
          <span v-for="c in customers" :key="c" :class="['row', test.has(c) ? 'test' : 'train']">{{ c }}</span>
        </div>
        <div class="arrow">Choose order categories from <b>all six customers</b>.</div>
        <p>A category seen only for c05 or c06 can enter the catalog used for evaluation.</p>
      </section>
      <section class="panel good">
        <h3><span class="badge">✓</span> Feature catalog fitted on the training fold</h3>
        <div class="rows">
          <span v-for="c in customers.filter(c => !test.has(c))" :key="c" class="row train">{{ c }}</span>
        </div>
        <div class="arrow">Choose order categories from <b>c01 through c04</b>.</div>
        <p>Transform c05 and c06 with that catalog. Their orders can supply feature values during prediction.</p>
      </section>
    </div>
    <figcaption><span class="key train"></span> training fold <span class="key test"></span> test fold</figcaption>
  </figure>
</template>

<style scoped>
.leakage { margin: 2rem 0; }
.panels { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
.panel { padding: 1.1rem; border: 1px solid var(--vp-c-divider); border-radius: 12px; }
.panel.good { border-color: color-mix(in srgb, var(--sl-pattern) 60%, transparent); background: color-mix(in srgb, var(--sl-pattern) 6%, var(--vp-c-bg)); }
h3 { display: flex; gap: .55rem; align-items: center; margin: 0 0 1rem; font-size: .95rem; font-weight: 600; color: var(--sl-ink); }
.badge { display: grid; place-items: center; width: 1.4rem; height: 1.4rem; border-radius: 50%; font-size: .75rem; color: var(--sl-paper); background: var(--vp-c-danger-1); flex: none; }
.good .badge { background: var(--sl-pattern); }
.rows { display: grid; grid-template-columns: repeat(6, 1fr); gap: .35rem; }
.row { padding: .45rem 0; border-radius: 6px; text-align: center; font: 600 .72rem/1 var(--vp-font-family-mono); }
.row.train { background: var(--vp-c-bg-soft); color: var(--vp-c-text-1); }
.row.test { background: color-mix(in srgb, var(--sl-sample) 20%, var(--vp-c-bg)); color: var(--sl-ink); outline: 1.5px dashed var(--sl-sample); }
.arrow {
  margin: .8rem 0;
  padding: .55rem .7rem;
  border-left: 3px solid var(--vp-c-danger-1);
  border-radius: 0 6px 6px 0;
  background: var(--vp-c-bg-soft);
  font-size: .8rem;
  line-height: 1.45;
}
.good .arrow { border-left-color: var(--sl-pattern); }
p { margin: 0; color: var(--vp-c-text-2); font-size: .85rem; line-height: 1.55; }
figcaption { display: flex; align-items: center; gap: .45rem; margin-top: .9rem; color: var(--vp-c-text-2); font-size: .8rem; }
.key { width: .9rem; height: .9rem; border-radius: 3px; background: var(--vp-c-bg-soft); border: 1px solid var(--vp-c-divider); }
.key.test { margin-left: .8rem; background: color-mix(in srgb, var(--sl-sample) 20%, var(--vp-c-bg)); border: 1.5px dashed var(--sl-sample); }
@media (max-width: 760px) { .panels { grid-template-columns: minmax(0, 1fr); } }
</style>
