<script setup lang="ts">
// Navigation tiles: each one names a destination and why to go there.
import { withBase } from 'vitepress'

defineProps<{ links: { title: string; text: string; href: string; tag?: string }[] }>()
const resolve = (href: string) => (/^https?:/.test(href) ? href : withBase(href))
</script>

<template>
  <div class="link-grid">
    <a v-for="link in links" :key="link.href" :href="resolve(link.href)" :target="/^https?:/.test(link.href) ? '_self' : undefined">
      <span v-if="link.tag" class="tag">{{ link.tag }}</span>
      <strong>{{ link.title }}</strong>
      <span class="text">{{ link.text }}</span>
      <span class="arrow" aria-hidden="true">→</span>
    </a>
  </div>
</template>

<style scoped>
.link-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(15rem, 1fr)); gap: .9rem; margin: 1.5rem 0; }
a {
  position: relative;
  display: grid;
  align-content: start;
  gap: .4rem;
  padding: 1.1rem 1.1rem 2.4rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg);
  color: inherit;
  text-decoration: none !important;
  transition: border-color .15s ease, transform .15s ease, box-shadow .15s ease;
}
a:hover { border-color: var(--sl-pattern); transform: translateY(-2px); box-shadow: 0 16px 32px -26px var(--sl-ink); }
.tag { color: var(--sl-sample); font: 600 .68rem/1 var(--vp-font-family-mono); letter-spacing: .07em; text-transform: uppercase; }
strong { font: 400 1.35rem/1.15 var(--sl-display); color: var(--sl-ink); }
.text { color: var(--vp-c-text-2); font-size: .86rem; line-height: 1.5; }
.arrow { position: absolute; left: 1.1rem; bottom: .9rem; color: var(--sl-sample); transition: transform .15s ease; }
a:hover .arrow { transform: translateX(4px); }
</style>
