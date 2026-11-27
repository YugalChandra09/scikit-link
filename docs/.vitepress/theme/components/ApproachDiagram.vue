<script setup lang="ts">
// The three approaches to relational machine learning, each drawn as a small
// Atlas latente plate: ink sheets for tables, a coral thread for the sample
// and eucalyptus for what is learned.
const approaches = [
  {
    key: 'flatten',
    name: 'Propositionalization',
    example: 'Deep Feature Synthesis, Featuretools',
    text: 'Aggregate each relationship into columns, then train any tabular model on one wide table.',
    strength: 'Simple and strong',
    cost: 'Conditions listed by hand',
  },
  {
    key: 'learner',
    name: 'Relational learners',
    example: 'TILDE, relational trees and forests',
    text: 'Search conditions on related rows while fitting, and keep them as readable splits.',
    strength: 'Learns the condition',
    cost: 'Few maintained libraries',
  },
  {
    key: 'deep',
    name: 'Relational deep learning',
    example: 'Graph neural networks, RelGT',
    text: 'Treat rows as nodes of a graph and learn embeddings by passing messages along keys.',
    strength: 'Top accuracy at scale',
    cost: 'GPU, hard to explain',
  },
]
</script>

<template>
  <figure class="approaches">
    <div class="grid">
      <article v-for="(a, i) in approaches" :key="a.key" :class="['plate', a.key]">
        <div class="art">
          <!-- 1. Tables aggregated into one wide table -->
          <svg v-if="a.key === 'flatten'" viewBox="0 0 260 150" role="img" aria-labelledby="t-flatten">
            <title id="t-flatten">Two related tables aggregated into one wide table</title>
            <g class="sheet" transform="translate(14 22) skewY(-8)">
              <rect width="64" height="44" rx="2" />
              <path d="M0 11h64M0 22h64M0 33h64M22 0v44" />
              <rect class="hit" x="0" y="11" width="22" height="11" />
            </g>
            <g class="sheet" transform="translate(14 84) skewY(-8)">
              <rect width="64" height="44" rx="2" />
              <path d="M0 11h64M0 22h64M0 33h64M22 0v44" />
              <rect class="hit" x="22" y="22" width="42" height="11" />
            </g>
            <path class="thread" d="M80 36 C 110 36 108 72 128 72" />
            <path class="thread" d="M80 104 C 110 104 108 76 128 76" />
            <circle class="node" cx="134" cy="74" r="10" />
            <text class="sigma" x="134" y="78.5">Σ</text>
            <path class="thread" d="M144 74 H 164" />
            <g class="sheet wide" transform="translate(166 46)">
              <rect width="82" height="56" rx="2" />
              <path d="M0 14h82M0 28h82M0 42h82M20 0v56M40 0v56M61 0v56" />
              <rect class="learned" x="20" y="14" width="62" height="14" />
              <rect class="row" x="0" y="14" width="20" height="14" />
            </g>
          </svg>

          <!-- 2. Tables feeding a tree whose split is a condition on related rows -->
          <svg v-else-if="a.key === 'learner'" viewBox="0 0 260 150" role="img" aria-labelledby="t-learner">
            <title id="t-learner">A related table feeding a decision tree whose split is a condition on its rows</title>
            <g class="sheet" transform="translate(12 42) skewY(-8)">
              <rect width="60" height="70" rx="2" />
              <path d="M0 14h60M0 28h60M0 42h60M0 56h60M24 0v70" />
              <rect class="hit" x="0" y="14" width="60" height="14" />
              <rect class="hit" x="0" y="42" width="60" height="14" />
            </g>
            <path class="thread" d="M74 64 C 100 60 102 30 122 30" />
            <rect class="split" x="122" y="16" width="122" height="28" rx="6" />
            <text class="code" x="183" y="34">count(orders[…]) &gt; 2</text>
            <path class="edge" d="M150 44 C 150 70 120 72 120 96" />
            <path class="edge taken" d="M216 44 C 216 70 214 72 214 96" />
            <rect class="leaf" x="88" y="96" width="64" height="26" rx="6" />
            <text class="label" x="120" y="113">standard</text>
            <rect class="leaf learned-leaf" x="182" y="96" width="64" height="26" rx="6" />
            <text class="label strong" x="214" y="113">premium</text>
          </svg>

          <!-- 3. Rows as a graph, messages, an embedding -->
          <svg v-else viewBox="0 0 260 150" role="img" aria-labelledby="t-deep">
            <title id="t-deep">Rows as nodes of a graph passing messages into an embedding vector</title>
            <g class="graph">
              <path d="M40 40 L84 68 L44 108 M84 68 L132 40 M84 68 L128 104 M132 40 L128 104 M44 108 L128 104" />
              <path class="msg" d="M40 40 L84 68 M44 108 L84 68 M132 40 L84 68" />
              <circle cx="40" cy="40" r="9" />
              <circle cx="44" cy="108" r="9" />
              <circle cx="132" cy="40" r="9" />
              <circle cx="128" cy="104" r="9" />
              <circle class="center" cx="84" cy="68" r="12" />
            </g>
            <path class="thread" d="M98 68 C 130 68 150 74 168 74" />
            <g class="vector" transform="translate(172 52)">
              <rect width="14" height="44" rx="3" style="opacity:.95" />
              <rect x="17" width="14" height="44" rx="3" style="opacity:.45" />
              <rect x="34" width="14" height="44" rx="3" style="opacity:.75" />
              <rect x="51" width="14" height="44" rx="3" style="opacity:.25" />
              <rect x="68" width="14" height="44" rx="3" style="opacity:.6" />
            </g>
            <text class="caption" x="213" y="114">embedding</text>
          </svg>
        </div>
        <div class="copy">
          <span class="num">0{{ i + 1 }}</span>
          <h4>{{ a.name }}</h4>
          <p class="example">{{ a.example }}</p>
          <p class="text">{{ a.text }}</p>
          <div class="chips">
            <span class="chip good">{{ a.strength }}</span>
            <span class="chip cost">{{ a.cost }}</span>
          </div>
        </div>
      </article>
    </div>
    <figcaption>scikit-link covers the first two approaches with the scikit-learn API.</figcaption>
  </figure>
</template>

<style scoped>
.approaches { margin: 2rem 0; }
.grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; }
.plate {
  display: grid;
  grid-template-rows: auto 1fr;
  overflow: hidden;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg);
  transition: transform .2s ease, border-color .2s ease;
}
.plate:hover { transform: translateY(-3px); border-color: color-mix(in srgb, var(--sl-ink) 35%, transparent); }
.art {
  padding: 14px 10px 6px;
  border-bottom: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-alt);
}
svg { display: block; width: 100%; height: auto; overflow: visible; }

.sheet rect { fill: var(--sl-paper); stroke: var(--sl-ink); stroke-width: 1.6; }
.sheet path { fill: none; stroke: var(--sl-ink); stroke-width: .8; opacity: .55; }
.sheet .hit { fill: var(--sl-sample); stroke: none; opacity: .9; }
.sheet .learned { fill: color-mix(in srgb, var(--sl-pattern) 35%, var(--sl-paper)); stroke: var(--sl-pattern); stroke-width: 1.4; }
.sheet .row { fill: var(--sl-sample); stroke: none; }
.thread { fill: none; stroke: var(--sl-sample); stroke-width: 2.6; stroke-linecap: round; }
.node { fill: var(--sl-paper); stroke: var(--sl-ink); stroke-width: 1.6; }
.sigma { fill: var(--sl-ink); font: 600 13px/1 var(--vp-font-family-base); text-anchor: middle; }

.split { fill: var(--sl-paper); stroke: var(--sl-ink); stroke-width: 1.6; }
.code { fill: var(--sl-ink); font: 500 9.5px var(--vp-font-family-mono); text-anchor: middle; }
.edge { fill: none; stroke: var(--sl-ink); stroke-width: 1.3; opacity: .45; }
.edge.taken { stroke: var(--sl-sample); stroke-width: 2.6; opacity: 1; }
.leaf { fill: var(--sl-paper); stroke: var(--sl-ink); stroke-width: 1.2; stroke-dasharray: 3 3; }
.learned-leaf { fill: color-mix(in srgb, var(--sl-pattern) 22%, var(--sl-paper)); stroke: var(--sl-pattern); stroke-width: 1.8; stroke-dasharray: none; }
.label { fill: var(--vp-c-text-2); font: 600 10px var(--vp-font-family-base); text-anchor: middle; }
.label.strong { fill: var(--sl-ink); }

.graph path { fill: none; stroke: var(--sl-ink); stroke-width: 1.2; opacity: .35; }
.graph .msg { stroke: var(--sl-pattern); stroke-width: 2.2; opacity: 1; stroke-dasharray: 4 4; animation: flow 1.6s linear infinite; }
.graph circle { fill: var(--sl-paper); stroke: var(--sl-ink); stroke-width: 1.6; }
.graph .center { fill: var(--sl-sample); stroke: var(--sl-ink); }
.vector rect { fill: var(--sl-pattern); }
.caption { fill: var(--vp-c-text-3); font: 500 9px var(--vp-font-family-mono); text-anchor: middle; letter-spacing: .06em; }
@keyframes flow { to { stroke-dashoffset: -16; } }
@media (prefers-reduced-motion: reduce) { .graph .msg { animation: none; } }

.copy { display: grid; align-content: start; gap: .35rem; padding: 1rem 1.1rem 1.15rem; }
.num { color: var(--sl-sample); font: 600 .7rem/1 var(--vp-font-family-mono); letter-spacing: .06em; }
h4 { margin: .1rem 0 0; font: 400 1.45rem/1.1 var(--sl-display); color: var(--sl-ink); }
.example { margin: 0 !important; color: var(--vp-c-text-3); font-size: .78rem; line-height: 1.4 !important; }
.text { margin: .35rem 0 .2rem !important; color: var(--vp-c-text-2); font-size: .86rem; line-height: 1.55; }
.chips { display: flex; flex-wrap: wrap; gap: .35rem; margin-top: .3rem; }
.chip { padding: .22rem .55rem; border-radius: 999px; font-size: .72rem; font-weight: 600; }
.chip.good { background: color-mix(in srgb, var(--sl-pattern) 16%, transparent); color: var(--vp-c-brand-1); }
.chip.cost { background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); }
figcaption { margin-top: .9rem; color: var(--vp-c-text-2); font-size: .85rem; }
@media (max-width: 860px) { .grid { grid-template-columns: minmax(0, 1fr); } .art { padding-inline: 18%; } }
</style>
