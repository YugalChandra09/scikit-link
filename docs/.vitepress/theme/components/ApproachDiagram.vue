<script setup lang="ts">
// The three approaches to relational machine learning, as three small pipelines.
const approaches = [
  {
    name: 'Propositionalization',
    example: 'Deep Feature Synthesis',
    steps: ['Related tables', 'Aggregate along each path', 'One wide table', 'Any tabular model'],
    good: 'Simple, strong baseline',
    cost: 'Conditions listed by hand',
    mark: 'pattern',
  },
  {
    name: 'Relational learners',
    example: 'TILDE, relational trees and forests',
    steps: ['Related tables', 'Search conditions on related rows', 'Rules in the splits'],
    good: 'Learns the condition, stays readable',
    cost: 'Fewer mature libraries',
    mark: 'sample',
  },
  {
    name: 'Relational deep learning',
    example: 'Graph neural networks, RelGT',
    steps: ['Related tables', 'Graph of rows', 'Message passing', 'Embeddings'],
    good: 'Top accuracy on large data',
    cost: 'GPU, PyTorch, hard to explain',
    mark: 'ink',
  },
]
</script>

<template>
  <figure class="approaches">
    <div class="grid">
      <section v-for="(a, i) in approaches" :key="a.name" :class="['card', a.mark]">
        <header>
          <span class="num">0{{ i + 1 }}</span>
          <h4>{{ a.name }}</h4>
          <p class="example">{{ a.example }}</p>
        </header>
        <ol class="flow">
          <li v-for="step in a.steps" :key="step">{{ step }}</li>
        </ol>
        <dl>
          <div><dt>Strength</dt><dd>{{ a.good }}</dd></div>
          <div><dt>Cost</dt><dd>{{ a.cost }}</dd></div>
        </dl>
      </section>
    </div>
    <figcaption>scikit-link covers the first two approaches with the scikit-learn API.</figcaption>
  </figure>
</template>

<style scoped>
.approaches { margin: 2rem 0; }
.grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; }
.card {
  --accent: var(--sl-ink);
  display: grid;
  grid-template-rows: auto 1fr auto;
  gap: 1rem;
  padding: 1.1rem;
  border: 1px solid var(--vp-c-divider);
  border-top: 3px solid var(--accent);
  border-radius: 12px;
  background: var(--vp-c-bg);
}
.card.pattern { --accent: var(--sl-pattern); }
.card.sample { --accent: var(--sl-sample); }
.num { color: var(--accent); font: 600 .72rem/1 var(--vp-font-family-mono); }
h4 { margin: .4rem 0 .15rem; font: 400 1.35rem/1.15 var(--sl-display); color: var(--sl-ink); }
.example { margin: 0; color: var(--vp-c-text-3); font-size: .8rem; line-height: 1.4; }
.flow { margin: 0; padding: 0; list-style: none; display: grid; gap: .35rem; }
.flow li {
  position: relative;
  margin: 0;
  padding: .4rem .6rem;
  border-radius: 6px;
  background: var(--vp-c-bg-soft);
  font: .76rem/1.35 var(--vp-font-family-mono);
  color: var(--vp-c-text-1);
}
.flow li + li { margin-top: .55rem; }
.flow li + li::before {
  content: '';
  position: absolute;
  top: -.65rem;
  left: 1rem;
  height: .5rem;
  border-left: 1.5px solid var(--accent);
}
.flow li:last-child { background: color-mix(in srgb, var(--accent) 14%, var(--vp-c-bg)); font-weight: 600; }
dl { margin: 0; display: grid; gap: .45rem; font-size: .8rem; line-height: 1.4; }
dl div { display: grid; grid-template-columns: 4.3rem 1fr; }
dt { color: var(--vp-c-text-3); font-weight: 500; margin: 0; }
dd { margin: 0; color: var(--vp-c-text-1); }
figcaption { margin-top: .9rem; color: var(--vp-c-text-2); font-size: .85rem; }
@media (max-width: 760px) { .grid { grid-template-columns: minmax(0, 1fr); } }
</style>
