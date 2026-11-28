<script setup lang="ts">
// Kicker and reading metadata above the H1 of every documentation page.
// The kicker is the sidebar group of the page, or the section of the site.
import { computed, onMounted, ref, watch } from 'vue'
import { useData, useRoute } from 'vitepress'

const { page, theme, frontmatter } = useData()
const route = useRoute()
const minutes = ref<number | null>(null)

const sections: Record<string, string> = {
  'relational-machine-learning': 'Concepts',
  compare: 'Comparison',
  roadmap: 'Roadmap',
  blog: 'Blog',
}

const kicker = computed(() => {
  if (frontmatter.value.kicker) return frontmatter.value.kicker as string
  const path = '/' + page.value.relativePath.replace(/\.md$/, '').replace(/(^|\/)index$/, '$1')
  const groups = (Array.isArray(theme.value.sidebar) ? theme.value.sidebar : []) as {
    text?: string
    items?: { link?: string }[]
  }[]
  for (const group of groups) {
    if (group.items?.some((item) => item.link === path || item.link === path.replace(/\/$/, ''))) {
      return group.text ?? null
    }
  }
  return sections[page.value.relativePath.split('/')[0].replace(/\.md$/, '')] ?? null
})

const updated = computed(() =>
  page.value.lastUpdated
    ? new Date(page.value.lastUpdated).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' })
    : null,
)

function measure() {
  const text = document.querySelector('.vp-doc')?.textContent ?? ''
  const words = text.trim().split(/\s+/).length
  minutes.value = Math.max(1, Math.round(words / 220))
}

onMounted(measure)
watch(() => route.path, () => setTimeout(measure, 0))
</script>

<template>
  <div v-if="kicker || minutes" class="doc-header" aria-hidden="true">
    <span v-if="kicker" class="kicker">{{ kicker }}</span>
    <span class="meta">
      <span v-if="minutes">{{ minutes }} min read</span>
      <span v-if="updated">Updated {{ updated }}</span>
    </span>
  </div>
</template>

<style scoped>
.doc-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: .5rem 1rem;
  margin-bottom: 1.4rem;
  padding-bottom: .9rem;
  border-bottom: 1px solid var(--vp-c-divider);
}
.kicker {
  display: inline-flex;
  align-items: center;
  gap: .55rem;
  color: var(--sl-sample);
  font: 600 .74rem/1 var(--vp-font-family-mono);
  letter-spacing: .08em;
  text-transform: uppercase;
}
.kicker::before {
  content: '';
  width: 1.4rem;
  height: 2px;
  background: var(--sl-sample);
}
.meta {
  display: inline-flex;
  gap: .9rem;
  color: var(--vp-c-text-3);
  font: 500 .74rem/1 var(--vp-font-family-mono);
}
.meta span + span::before {
  content: '·';
  margin-right: .9rem;
}
</style>
