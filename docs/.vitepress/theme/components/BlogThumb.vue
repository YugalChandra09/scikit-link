<script setup lang="ts">
import { computed } from 'vue'
import { thumbs } from '../blogThumbs'

const props = defineProps<{ slug: string; label?: string }>()
// Each thumbnail gets its own hatch pattern id, so ids stay unique on a page.
const id = computed(() => `sl-hatch-${props.slug}`)
const markup = computed(() => thumbs[props.slug]?.replaceAll('url(#H)', `url(#${id.value})`))
</script>

<template>
  <svg
    v-if="markup"
    class="sl-thumb"
    viewBox="0 0 320 200"
    role="img"
    :aria-label="label"
    :aria-hidden="label ? undefined : 'true'"
  >
    <defs>
      <pattern :id="id" width="5" height="5" patternUnits="userSpaceOnUse">
        <path d="M-1 1 1 -1 M0 5 5 0 M4 6 6 4" class="hatch" />
      </pattern>
    </defs>
    <g v-html="markup" />
  </svg>
</template>

<style>
.sl-thumb { --ink: var(--sl-ink, #36203d); --coral: var(--sl-sample, #e8704f); --green: var(--sl-pattern, #35877b); --paper: var(--sl-paper, #fff); }
.sl-thumb .sheet { fill: var(--paper); stroke: var(--ink); stroke-width: 2.2; stroke-linejoin: round; }
.sl-thumb .leafsheet { fill: color-mix(in srgb, var(--green) 22%, var(--paper)); }
.sl-thumb .leafcsheet { fill: color-mix(in srgb, var(--coral) 26%, var(--paper)); }
.sl-thumb .est { fill: color-mix(in srgb, var(--green) 16%, var(--paper)); }
.sl-thumb .tag { fill: color-mix(in srgb, var(--coral) 18%, var(--paper)); stroke-width: 1.6; }
.sl-thumb .shade { stroke: none; }
.sl-thumb .rule { fill: none; stroke: var(--ink); stroke-width: .8; opacity: .7; }
.sl-thumb .rule.hd { stroke-width: 1.3; opacity: 1; }
.sl-thumb .fine { fill: none; stroke: var(--ink); stroke-width: .9; stroke-linecap: round; opacity: .55; }
.sl-thumb .cell { fill: var(--coral); opacity: .85; }
.sl-thumb .thread { fill: none; stroke: var(--coral); stroke-width: 2.6; stroke-linecap: round; }
.sl-thumb .knot { fill: var(--coral); stroke: var(--paper); stroke-width: 1.5; }
.sl-thumb .branch { fill: none; stroke: var(--ink); stroke-width: 2; stroke-linecap: round; }
.sl-thumb .tip { fill: none; stroke: var(--ink); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.sl-thumb .node { fill: var(--paper); stroke: var(--ink); stroke-width: 2; }
.sl-thumb .leafg { fill: var(--green); stroke: var(--paper); stroke-width: 1.2; }
.sl-thumb .leafc { fill: var(--coral); stroke: var(--paper); stroke-width: 1.2; }
.sl-thumb .wall { fill: color-mix(in srgb, var(--coral) 30%, var(--paper)); stroke: var(--coral); stroke-width: 2; }
.sl-thumb .drop { fill: var(--coral); }
.sl-thumb .boxside { fill: color-mix(in srgb, var(--green) 18%, var(--paper)); }
.sl-thumb .boxline { fill: none; stroke: var(--ink); stroke-width: 2.2; stroke-linejoin: round; }
.sl-thumb .boxflap { fill: var(--paper); stroke: var(--ink); stroke-width: 2.2; stroke-linejoin: round; }
.sl-thumb .spark { fill: none; stroke: var(--coral); stroke-width: 2; stroke-linecap: round; }
.sl-thumb text { fill: var(--ink); font: 600 10px/1 'JetBrains Mono', ui-monospace, monospace; }
.sl-thumb .lab { font-size: 9.5px; }
.sl-thumb .num { fill: var(--coral); font-weight: 700; font-size: 9px; }
.sl-thumb .hatch { stroke: var(--ink); stroke-width: .7; }
</style>
