<script setup lang="ts">
// What one sample can read: the orders of one customer around its cutoff.
// Positions are percentages of the track; the cutoff sits at CUT.
const CUT = 56
const HORIZON = 82
const orders = [6, 14, 21, 33, 40, 47, 52, 56, 63, 71, 88, 95]
const kind = (at: number) => (at < CUT ? 'seen' : at < HORIZON ? 'label' : 'later')
</script>

<template>
  <figure class="cutoff-timeline" aria-labelledby="cutoff-timeline-caption">
    <div class="track" role="img" aria-label="A timeline of one customer's orders. Orders before the cutoff feed the features and splits; orders in the label window after it only decide the label; later orders are not used for this sample.">
      <span class="zone seen" :style="{ width: CUT + '%' }"></span>
      <span class="zone label" :style="{ left: CUT + '%', width: HORIZON - CUT + '%' }"></span>
      <span class="zone later" :style="{ left: HORIZON + '%', width: 100 - HORIZON + '%' }"></span>
      <span
        v-for="at in orders"
        :key="at"
        :class="['order', kind(at)]"
        :style="{ left: at + '%' }"
      ></span>
      <span class="cut" :style="{ left: CUT + '%' }"><b>cutoff</b></span>
      <span class="cut end" :style="{ left: HORIZON + '%' }"><b>cutoff + label_horizon</b></span>
    </div>
    <div class="legend">
      <p class="seen"><span class="dot"></span><b>Before the cutoff.</b> Features, splits and explanations read these orders.</p>
      <p class="label"><span class="dot"></span><b>Label window.</b> Only your code that computes <code>y</code> reads these. With <code>label_horizon</code>, <code>TemporalCutoffSplit</code> drops training samples whose window reaches the test period.</p>
      <p class="later"><span class="dot"></span><b>Later.</b> Not used for this sample; a later cutoff of the same customer can read them.</p>
    </div>
    <figcaption id="cutoff-timeline-caption">
      One sample is one customer at one cutoff. An order dated exactly at the cutoff counts as after it. The label window ends at cutoff + <code>label_horizon</code>, the parameter of <code>TemporalCutoffSplit</code> described below.
    </figcaption>
  </figure>
</template>

<style scoped>
.cutoff-timeline { margin: 2rem 0; }
.track { position: relative; height: 4.6rem; margin: 0 .4rem; }
.zone { position: absolute; top: 2rem; height: .55rem; border-radius: 99px; }
.zone.seen { left: 0; background: color-mix(in srgb, var(--sl-pattern) 45%, var(--vp-c-bg)); }
.zone.label { background: color-mix(in srgb, var(--sl-sample) 35%, var(--vp-c-bg)); }
.zone.later { background: var(--vp-c-divider); }
.order {
  position: absolute;
  top: 1.98rem;
  width: .6rem;
  height: .6rem;
  margin-left: -.3rem;
  border-radius: 50%;
  border: 2px solid var(--vp-c-bg);
  box-sizing: content-box;
}
.order.seen { background: var(--sl-pattern); }
.order.label { background: var(--sl-sample); }
.order.later { background: var(--vp-c-text-3); }
.cut {
  position: absolute;
  top: 1.1rem;
  height: 2.6rem;
  border-left: 2px solid var(--sl-ink);
}
.cut b {
  position: absolute;
  top: -1.2rem;
  transform: translateX(-50%);
  white-space: nowrap;
  font: 600 .72rem/1 var(--vp-font-family-mono);
  color: var(--sl-ink);
}
.cut.end { border-left-style: dashed; border-left-color: var(--vp-c-text-3); }
.cut.end b { top: auto; bottom: -1.1rem; transform: translateX(-60%); color: var(--vp-c-text-2); font-weight: 500; }
.legend { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .8rem; margin-top: 1.2rem; }
.legend p { margin: 0; font-size: .85rem; line-height: 1.5; color: var(--vp-c-text-2); }
.legend b { color: var(--vp-c-text-1); }
.dot { display: inline-block; width: .6rem; height: .6rem; margin-right: .4rem; border-radius: 50%; vertical-align: .05rem; }
.seen .dot { background: var(--sl-pattern); }
.label .dot { background: var(--sl-sample); }
.later .dot { background: var(--vp-c-text-3); }
figcaption { margin-top: .9rem; color: var(--vp-c-text-2); font-size: .8rem; }
@media (max-width: 640px) {
  .legend { grid-template-columns: minmax(0, 1fr); }
  .cut.end b { transform: translateX(-85%); }
}
</style>
