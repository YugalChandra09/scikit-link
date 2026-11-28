<script setup lang="ts">
// Navigation tiles. Each tile has an Atlas latente pictogram drawn for its
// destination, a serif title, one line of text and the path it leads to.
import { withBase } from 'vitepress'

type Icon =
  | 'install' | 'api' | 'contribute' | 'changes' | 'concepts' | 'compare' | 'roadmap' | 'benchmarks'
  | 'tutorials' | 'recipes' | 'data' | 'pipeline' | 'evaluate' | 'inspect' | 'ecosystem' | 'speed'

defineProps<{ links: { title: string; text: string; href: string; tag?: string; icon?: Icon }[] }>()

const external = (href: string) => /^https?:/.test(href)
const resolve = (href: string) => (external(href) ? href : withBase(href))
const shown = (href: string) => (external(href) ? new URL(href).pathname : href)
</script>

<template>
  <div class="link-grid">
    <a
      v-for="link in links"
      :key="link.href"
      :href="resolve(link.href)"
      :target="external(link.href) ? '_self' : undefined"
    >
      <span class="icon" aria-hidden="true">
        <svg viewBox="0 0 48 48">
          <template v-if="link.icon === 'install'">
            <rect class="frame" x="6" y="10" width="36" height="28" rx="3" />
            <path class="ink" d="M6 17h36" />
            <path class="accent" d="M13 24l5 4-5 4" />
            <path class="ink" d="M22 32h10" />
          </template>
          <template v-else-if="link.icon === 'api'">
            <path class="ink" d="M17 10c-5 0-5 3-5 7v3c0 2-2 4-4 4 2 0 4 2 4 4v3c0 4 0 7 5 7" />
            <path class="ink" d="M31 10c5 0 5 3 5 7v3c0 2 2 4 4 4-2 0-4 2-4 4v3c0 4 0 7-5 7" />
            <circle class="accent-fill" cx="24" cy="24" r="3.5" />
          </template>
          <template v-else-if="link.icon === 'contribute'">
            <circle class="frame" cx="15" cy="11" r="4" />
            <circle class="frame" cx="15" cy="37" r="4" />
            <circle class="accent-fill" cx="33" cy="17" r="4" />
            <path class="ink" d="M15 15v18" />
            <path class="accent" d="M33 21c0 8-18 6-18 12" />
          </template>
          <template v-else-if="link.icon === 'changes'">
            <rect class="frame" x="10" y="6" width="28" height="36" rx="3" />
            <path class="ink" d="M16 15h16M16 22h16M16 29h10" />
            <path class="accent" d="M16 36h6" />
          </template>
          <template v-else-if="link.icon === 'concepts'">
            <g transform="skewY(-10)">
              <rect class="frame" x="5" y="15" width="16" height="22" rx="1.5" />
              <rect class="frame" x="27" y="19" width="16" height="22" rx="1.5" />
              <rect class="hit" x="5" y="22" width="16" height="5" />
              <rect class="hit" x="27" y="28" width="16" height="5" />
            </g>
            <path class="accent" d="M21 21c4 0 3 6 6 6" />
          </template>
          <template v-else-if="link.icon === 'compare'">
            <rect class="frame" x="6" y="8" width="36" height="32" rx="3" />
            <path class="ink" d="M6 18h36M6 29h36M19 8v32" />
            <rect class="learned" x="19" y="18" width="12" height="22" />
            <path class="accent" d="M22 23.5l2 2 4-4" />
          </template>
          <template v-else-if="link.icon === 'roadmap'">
            <path class="ink dashed" d="M8 38c10 0 8-14 16-14s6-14 16-14" />
            <circle class="accent-fill" cx="8" cy="38" r="4" />
            <circle class="frame" cx="24" cy="24" r="4" />
            <circle class="frame" cx="40" cy="10" r="4" />
          </template>
          <template v-else-if="link.icon === 'tutorials'">
            <path class="ink" d="M6 40h10v-9h10v-9h10v-9h6" />
            <circle class="frame" cx="11" cy="35" r="2.5" />
            <circle class="frame" cx="21" cy="26" r="2.5" />
            <circle class="accent-fill" cx="31" cy="17" r="3.5" />
            <path class="accent" d="M11 35c3-4 6-6 10-9s7-6 10-9" />
          </template>
          <template v-else-if="link.icon === 'recipes'">
            <rect class="frame" x="9" y="6" width="30" height="36" rx="3" />
            <path class="accent" d="M14 15l2.5 2.5 4-4.5M14 25l2.5 2.5 4-4.5" />
            <path class="ink" d="M24 16h10M24 26h10M14 35h20" />
          </template>
          <template v-else-if="link.icon === 'data'">
            <rect class="frame" x="5" y="7" width="22" height="17" rx="2" />
            <path class="ink" d="M5 13h22M13 13v11" />
            <rect class="frame" x="21" y="24" width="22" height="17" rx="2" />
            <path class="ink" d="M21 30h22M29 30v11" />
            <rect class="hit" x="5.5" y="17" width="7" height="4" />
            <rect class="hit" x="21.5" y="34" width="7" height="4" />
            <path class="accent" d="M9 21c0 9 4 12 12 13" />
          </template>
          <template v-else-if="link.icon === 'pipeline'">
            <rect class="frame" x="3" y="17" width="12" height="14" rx="2" />
            <rect class="learned" x="19" y="17" width="12" height="14" rx="2" />
            <path class="ink" d="M15 24h4M31 24h4" />
            <path class="ink" d="M6 22h6M6 26h6" />
            <circle class="accent-fill" cx="40" cy="24" r="4.5" />
          </template>
          <template v-else-if="link.icon === 'evaluate'">
            <rect class="frame" x="6" y="8" width="36" height="7" rx="1.5" />
            <rect class="frame" x="6" y="20.5" width="36" height="7" rx="1.5" />
            <rect class="frame" x="6" y="33" width="36" height="7" rx="1.5" />
            <rect class="hit" x="6.5" y="8.5" width="11" height="6" />
            <rect class="hit" x="18.5" y="21" width="11" height="6" />
            <rect class="hit" x="30.5" y="33.5" width="11" height="6" />
          </template>
          <template v-else-if="link.icon === 'inspect'">
            <path class="ink" d="M24 11L13 24M24 11l11 13M13 24l-6 12M13 24l6 12M35 24l-5 12M35 24l6 12" />
            <path class="accent" d="M24 11L13 24l6 12" />
            <circle class="frame" cx="24" cy="10" r="4" />
            <circle class="frame" cx="13" cy="24" r="3.5" />
            <circle class="frame" cx="35" cy="24" r="3.5" />
            <circle class="frame" cx="7" cy="37" r="2.5" />
            <circle class="accent-fill" cx="19" cy="37" r="3.5" />
            <circle class="frame" cx="30" cy="37" r="2.5" />
            <circle class="frame" cx="41" cy="37" r="2.5" />
          </template>
          <template v-else-if="link.icon === 'ecosystem'">
            <rect class="frame" x="4" y="16" width="22" height="16" rx="8" />
            <rect class="ink" x="22" y="16" width="22" height="16" rx="8" />
            <path class="accent" d="M22 24h4" />
            <circle class="accent-fill" cx="24" cy="24" r="2.6" />
          </template>
          <template v-else-if="link.icon === 'speed'">
            <path class="ink" d="M20 6h8M24 6v6M36 13l3-3" />
            <circle class="frame" cx="24" cy="27" r="15" />
            <path class="ink" d="M24 15v3M36 27h-3M12 27h3" />
            <path class="accent" d="M24 27l8-8" />
            <circle class="accent-fill" cx="24" cy="27" r="2.6" />
          </template>
          <template v-else>
            <path class="ink" d="M8 40h32" />
            <rect class="frame" x="10" y="24" width="7" height="16" />
            <rect class="learned" x="21" y="14" width="7" height="26" />
            <rect class="hit" x="32" y="18" width="7" height="22" />
          </template>
        </svg>
      </span>
      <span class="body">
        <span v-if="link.tag" class="tag">{{ link.tag }}</span>
        <strong>{{ link.title }}</strong>
        <span class="text">{{ link.text }}</span>
      </span>
      <span class="foot">
        <code>{{ shown(link.href) }}</code>
        <span class="arrow" aria-hidden="true">→</span>
      </span>
    </a>
  </div>
</template>

<style scoped>
.link-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(15.5rem, 1fr));
  gap: 1rem;
  margin: 1.5rem 0 2rem;
}
a {
  display: grid;
  grid-template-rows: auto 1fr auto;
  gap: 1rem;
  padding: 1.15rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  background: var(--vp-c-bg);
  color: inherit;
  text-decoration: none !important;
  transition: border-color .15s ease, transform .15s ease;
}
a:hover { border-color: var(--sl-ink); transform: translateY(-2px); }

.icon {
  display: grid;
  place-items: center;
  width: 3.4rem;
  height: 3.4rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg-alt);
  transition: background-color .15s ease, border-color .15s ease;
}
a:hover .icon { border-color: var(--sl-ink); background: var(--vp-c-bg); }
svg { width: 2.3rem; height: 2.3rem; overflow: visible; }
svg .frame { fill: var(--sl-paper); stroke: var(--sl-ink); stroke-width: 2; }
svg .ink { fill: none; stroke: var(--sl-ink); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
svg .dashed { stroke-dasharray: 3 4; }
svg .accent { fill: none; stroke: var(--sl-sample); stroke-width: 2.6; stroke-linecap: round; stroke-linejoin: round; }
svg .accent-fill { fill: var(--sl-sample); stroke: var(--sl-ink); stroke-width: 1.5; }
svg .hit { fill: var(--sl-sample); }
svg .learned { fill: color-mix(in srgb, var(--sl-pattern) 40%, var(--sl-paper)); stroke: var(--sl-pattern); stroke-width: 1.5; }

.body { display: grid; gap: .35rem; align-content: start; }
.tag { color: var(--sl-sample); font: 600 .66rem/1 var(--vp-font-family-mono); letter-spacing: .08em; text-transform: uppercase; }
strong { font: 400 1.4rem/1.12 var(--sl-display); color: var(--sl-ink); }
.text { color: var(--vp-c-text-2); font-size: .86rem; line-height: 1.5; }

.foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: .5rem;
  padding-top: .8rem;
  border-top: 1px dashed var(--vp-c-divider);
}
.foot code {
  padding: 0 !important;
  background: none !important;
  color: var(--vp-c-text-3) !important;
  font-size: .72rem !important;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.arrow { color: var(--sl-sample); transition: transform .15s ease; }
a:hover .arrow { transform: translateX(4px); }
</style>
