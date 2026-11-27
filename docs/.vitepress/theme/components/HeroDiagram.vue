<script setup lang="ts">
// Home page illustration: rows of related tables become one row of features
// per sample. Colors come from the design tokens in custom.css.
</script>

<template>
  <svg
    class="hero-diagram"
    viewBox="0 0 420 340"
    role="img"
    aria-labelledby="hero-diagram-title"
  >
    <title id="hero-diagram-title">
      Customers, orders and products are aggregated into one feature row per customer
    </title>

    <g class="link">
      <path d="M150 78 C 200 78, 190 150, 240 150" />
      <path d="M150 250 C 200 250, 190 180, 240 180" />
      <path d="M300 205 V 262" marker-end="url(#hero-arrow)" />
    </g>
    <defs>
      <marker id="hero-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M0 0 L10 5 L0 10 z" class="arrow-head" />
      </marker>
    </defs>

    <g class="table" transform="translate(20 30)">
      <rect width="130" height="96" rx="10" />
      <text class="name" x="14" y="26">customers</text>
      <text x="14" y="50">id</text>
      <text x="14" y="70">country</text>
      <text x="14" y="88">segment</text>
    </g>

    <g class="table" transform="translate(20 204)">
      <rect width="130" height="96" rx="10" />
      <text class="name" x="14" y="26">products</text>
      <text x="14" y="50">id</text>
      <text x="14" y="70">category</text>
      <text x="14" y="88">price</text>
    </g>

    <g class="table accent" transform="translate(240 108)">
      <rect width="150" height="96" rx="10" />
      <text class="name" x="14" y="26">orders</text>
      <text x="14" y="50">customer_id</text>
      <text x="14" y="70">type</text>
      <text x="14" y="88">amount</text>
    </g>

    <g class="features" transform="translate(166 270)">
      <rect width="244" height="50" rx="10" />
      <text x="14" y="21">count(orders[type == 'express'])</text>
      <text x="14" y="39">mean(orders.amount)</text>
    </g>
  </svg>
</template>

<style scoped>
.hero-diagram {
  width: 100%;
  max-width: 420px;
  height: auto;
  font-family: var(--vp-font-family-mono);
}

.table rect,
.features rect {
  fill: var(--sl-diagram-surface);
  stroke: var(--sl-diagram-border);
  stroke-width: 1.5;
}

.table.accent rect {
  stroke: var(--sl-indigo-soft);
}

.features rect {
  stroke: var(--sl-teal);
}

text {
  font-size: 12px;
  fill: var(--sl-diagram-muted);
}

text.name {
  font-size: 13px;
  font-weight: 700;
  fill: var(--sl-diagram-text);
}

.features text {
  font-size: 11px;
  fill: var(--sl-diagram-text);
}

.link path {
  fill: none;
  stroke: var(--sl-indigo-soft);
  stroke-width: 1.5;
  stroke-dasharray: 4 4;
}

.arrow-head {
  fill: var(--sl-indigo-soft);
  stroke: none;
}
</style>
