<script setup lang="ts">
// How label_horizon and gap separate the last training cutoff from the first test cutoff.
</script>

<template>
  <figure class="horizon-gap" aria-labelledby="horizon-gap-caption">
    <div class="bar" role="img" aria-label="After the last training cutoff c come the label period (label_horizon, 60 days here) and the gap (30 days here); together they end at or before the first test cutoff.">
      <span class="seg train"><b>training cutoffs</b></span>
      <span class="seg horizon"><b>label_horizon</b><small>60D</small></span>
      <span class="seg gap"><b>gap</b><small>30D</small></span>
      <span class="seg test"><b>test cutoffs</b></span>
    </div>
    <div class="marks">
      <span class="mark" style="left: 30%"><code>c</code>, the last training cutoff</span>
      <span class="mark right" style="left: 75%">first test cutoff</span>
    </div>
    <figcaption id="horizon-gap-caption">
      A training cutoff <code>c</code> enters a fold only when
      <code>c + label_horizon + gap</code> is at or before the first test cutoff,
      so no training label reads a day that the test period predicts.
    </figcaption>
  </figure>
</template>

<style scoped>
.horizon-gap { margin: 2rem 0; }
.bar { display: grid; grid-template-columns: 30fr 30fr 15fr 25fr; height: 3rem; border-radius: 10px; overflow: hidden; }
.seg { display: flex; flex-direction: column; justify-content: center; align-items: center; gap: .1rem; min-width: 0; padding: 0 .3rem; text-align: center; }
.seg b { font: 600 .75rem/1.15 var(--vp-font-family-mono); color: var(--sl-ink); overflow-wrap: anywhere; }
.seg small { font: 500 .7rem/1 var(--vp-font-family-mono); color: var(--vp-c-text-2); }
.train { background: color-mix(in srgb, var(--sl-pattern) 40%, var(--vp-c-bg)); }
.horizon { background: color-mix(in srgb, var(--sl-sample) 30%, var(--vp-c-bg)); }
.gap { background: repeating-linear-gradient(135deg, var(--vp-c-bg-soft) 0 6px, var(--vp-c-divider) 6px 8px); }
.test { background: color-mix(in srgb, var(--sl-sample) 12%, var(--vp-c-bg)); outline: 1.5px dashed var(--sl-sample); outline-offset: -1.5px; border-radius: 0 10px 10px 0; }
.marks { position: relative; height: 2.8rem; }
.mark { position: absolute; top: 0; padding-top: .9rem; border-left: 2px solid var(--sl-ink); padding-left: .35rem; font-size: .75rem; line-height: 1.3; color: var(--vp-c-text-2); max-width: 45%; }
.mark.right { border-left-style: dashed; }
figcaption { margin-top: .8rem; color: var(--vp-c-text-2); font-size: .85rem; line-height: 1.55; }
@media (max-width: 640px) {
  .seg b { font-size: .62rem; overflow-wrap: normal; white-space: normal; }
  .marks { height: 3.6rem; }
}
</style>
