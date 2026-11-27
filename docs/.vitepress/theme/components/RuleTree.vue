<script setup lang="ts">
// A fitted relational decision tree, drawn as the reader would follow it.
// The coral path is the prediction for one selected customer.
</script>

<template>
  <figure class="rule-tree" aria-labelledby="rule-tree-caption">
    <div class="node root">
      <span class="label">split</span>
      <code>count(orders[type == 'express' &amp; amount &gt; 137.5]) &gt; 2.5</code>
    </div>
    <svg class="links" viewBox="0 0 400 56" preserveAspectRatio="none" aria-hidden="true">
      <path class="no" d="M200 0 C200 28 100 28 100 56" />
      <path class="yes" d="M200 0 C200 28 300 28 300 56" />
    </svg>
    <div class="branches">
      <div class="branch">
        <span class="edge">no</span>
        <div class="node">
          <span class="label">split</span>
          <code>customers.country in {'CO', 'PE'}</code>
        </div>
        <div class="leaves">
          <div class="leaf"><span class="edge">yes</span>standard</div>
          <div class="leaf"><span class="edge">no</span>premium</div>
        </div>
      </div>
      <div class="branch taken">
        <span class="edge">yes</span>
        <div class="leaf final">
          <span class="label">prediction</span>
          premium
          <small>3 express orders above 137.5</small>
        </div>
      </div>
    </div>
    <figcaption id="rule-tree-caption">
      Each split reads as a sentence about the related rows. The coral path is the
      prediction for one customer.
    </figcaption>
  </figure>
</template>

<style scoped>
.rule-tree {
  margin: 0;
  padding: clamp(1.25rem, 3vw, 2rem);
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  background:
    radial-gradient(circle at 1px 1px, var(--vp-c-divider) 1px, transparent 0) 0 0 / 18px 18px,
    var(--vp-c-bg);
}
.node, .leaf {
  position: relative;
  padding: .7rem .9rem;
  border: 1px solid var(--sl-ink);
  border-radius: 8px;
  background: var(--vp-c-bg);
  font-size: .9rem;
}
.node code {
  display: block;
  padding: 0;
  background: none;
  color: var(--sl-ink);
  font-size: .8rem;
  line-height: 1.45;
  overflow-wrap: anywhere;
}
.label {
  display: block;
  margin-bottom: .2rem;
  color: var(--vp-c-text-2);
  font: 600 .66rem/1 var(--vp-font-family-base);
  letter-spacing: .08em;
  text-transform: uppercase;
}
.root { max-width: 26rem; margin-inline: auto; box-shadow: 0 0 0 3px var(--vp-c-bg), 0 0 0 4px var(--sl-sample); }
.links { display: block; width: 100%; height: 44px; overflow: visible; }
.links path { fill: none; stroke: var(--sl-ink); stroke-width: 1.4; vector-effect: non-scaling-stroke; opacity: .45; }
.links path.yes { stroke: var(--sl-sample); stroke-width: 3; opacity: 1; }
.branches { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
.branch { display: grid; gap: .55rem; align-content: start; }
.edge {
  justify-self: center;
  color: var(--vp-c-text-2);
  font: 600 .72rem/1 var(--vp-font-family-mono);
}
.leaves { display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; }
.leaf {
  display: grid;
  gap: .3rem;
  justify-items: center;
  text-align: center;
  border-style: dashed;
  color: var(--vp-c-text-2);
  font-weight: 600;
}
.leaf .edge { font-weight: 500; }
.taken > .edge { color: var(--sl-sample); }
.leaf.final {
  border: 2px solid var(--sl-pattern);
  background: color-mix(in srgb, var(--sl-pattern) 10%, var(--vp-c-bg));
  color: var(--sl-ink);
  font-size: 1.05rem;
}
.leaf.final small { color: var(--vp-c-text-2); font-weight: 400; font-size: .78rem; }
figcaption { margin-top: 1.2rem; color: var(--vp-c-text-2); font-size: .875rem; line-height: 1.55; }
figcaption b { color: var(--sl-ink); }

@media (max-width: 520px) {
  .leaves { grid-template-columns: 1fr; }
}
</style>
