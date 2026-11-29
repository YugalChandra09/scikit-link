<script setup lang="ts">
import { computed } from 'vue'
import { thumbs } from '../blogThumbs'

const props = defineProps<{ slug: string; label?: string }>()
const markup = computed(() => thumbs[props.slug])
</script>

<template>
  <svg
    v-if="markup"
    class="sl-thumb"
    viewBox="0 0 240 150"
    role="img"
    :aria-label="label"
    :aria-hidden="label ? undefined : 'true'"
    v-html="markup"
  />
</template>

<style>
.sl-thumb { --ink: var(--sl-ink, #36203d); --coral: var(--sl-sample, #e8704f); --green: var(--sl-pattern, #35877b); --paper: var(--sl-paper, #fff); }
.sl-thumb path, .sl-thumb rect, .sl-thumb circle { fill: none; stroke-linecap: round; stroke-linejoin: round; }
.sl-thumb .i { stroke: var(--ink); stroke-width: 1.6; }
.sl-thumb .l { stroke: var(--ink); stroke-width: 1; opacity: .45; }
.sl-thumb .c { stroke: var(--coral); stroke-width: 1.8; }
.sl-thumb .dash { stroke: var(--coral); stroke-width: 1.5; stroke-dasharray: 3 4; }
.sl-thumb .fs { fill: color-mix(in srgb, var(--ink) 7%, transparent); stroke: none; }
.sl-thumb .fp { fill: color-mix(in srgb, var(--green) 16%, transparent); stroke: none; }
.sl-thumb .fc { fill: color-mix(in srgb, var(--coral) 22%, transparent); stroke: none; }
.sl-thumb .fg { fill: color-mix(in srgb, var(--green) 30%, transparent); stroke: none; }
.sl-thumb .hc { fill: color-mix(in srgb, var(--coral) 45%, transparent); stroke: none; }
.sl-thumb .dc { fill: var(--coral); stroke: none; }
.sl-thumb .dg { fill: var(--green); stroke: none; }
.sl-thumb .dropf { fill: var(--coral); stroke: var(--coral); stroke-width: 1; }
.sl-thumb text { fill: var(--ink); font: 500 9px/1 'JetBrains Mono', ui-monospace, monospace; }
.sl-thumb .t { fill: var(--coral); font-size: 8px; letter-spacing: .06em; }
.sl-thumb .tb { font-weight: 700; font-size: 10px; }
.sl-thumb .tn { fill: var(--coral); font-weight: 700; }
.sl-thumb .tm { font-size: 9px; }
</style>
