<script setup lang="ts">
// Lets readers move between documentation versions. The list comes from
// /versions.json at run time, so a frozen release build also offers versions
// published after it. The list known at build time is the fallback.
// Switching keeps the current page when it exists in the target version.
import { computed, onMounted, ref } from 'vue'
import { useData } from 'vitepress'

const props = defineProps<{ screen?: boolean }>()

const current = __DOCS_VERSION__
const site = __SITE_URL__
const versions = ref<string[]>(__RELEASED__)
const stable = ref<string | null>(__RELEASED__[0] ?? null)
const { page } = useData()

onMounted(async () => {
  try {
    const response = await fetch(`${site}/versions.json`, { cache: 'no-cache' })
    const data = (await response.json()) as { stable: string | null; versions: string[] }
    versions.value = data.versions
    stable.value = data.stable
  } catch {
    // Offline or local preview: keep the list known at build time.
  }
})

const options = computed(() => [
  ...(stable.value ? [{ value: 'stable', label: `${stable.value} (stable)` }] : []),
  ...versions.value.filter((v) => v !== stable.value).map((v) => ({ value: v, label: v })),
  { value: 'dev', label: 'dev (unreleased)' },
])

const selected = computed(() => (current === stable.value ? 'stable' : current))

function pagePath() {
  return page.value.relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')
}

async function go(event: Event) {
  const target = (event.target as HTMLSelectElement).value
  const home = `${site}/${target}/`
  const samePage = home + pagePath()
  try {
    const response = await fetch(samePage, { method: 'HEAD' })
    window.location.href = response.ok ? samePage : home
  } catch {
    window.location.href = home
  }
}
</script>

<template>
  <label v-if="current !== 'root'" class="version-switcher" :class="{ screen: props.screen }">
    <span class="visually-hidden">Documentation version</span>
    <select :value="selected" @change="go">
      <option v-for="option in options" :key="option.value" :value="option.value">
        {{ option.label }}
      </option>
    </select>
  </label>
</template>

<style scoped>
.version-switcher {
  position: relative;
  display: inline-flex;
  align-items: center;
  margin-left: 12px;
}

.version-switcher.screen {
  display: flex;
  margin: 24px 0 0;
}

.version-switcher::after {
  content: '';
  position: absolute;
  right: 12px;
  width: 6px;
  height: 6px;
  border-right: 1.5px solid var(--vp-c-text-2);
  border-bottom: 1.5px solid var(--vp-c-text-2);
  transform: translateY(-2px) rotate(45deg);
  pointer-events: none;
}

select {
  appearance: none;
  padding: 5px 30px 5px 12px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 999px;
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-1);
  font: 500 13px/1.4 var(--vp-font-family-mono);
  cursor: pointer;
  transition: border-color .15s ease;
}

.screen select {
  width: 100%;
  padding: 10px 30px 10px 14px;
  font-size: 14px;
}

select:hover,
select:focus-visible {
  border-color: var(--vp-c-brand-1);
  outline: none;
}

.visually-hidden {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
}

@media (max-width: 767px) {
  .version-switcher:not(.screen) {
    display: none;
  }
}
</style>
