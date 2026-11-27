<script setup lang="ts">
// Tells readers when they are not on the stable documentation. Development
// builds always show it. Numbered versions ask the site which release is stable,
// so an old frozen build learns about newer releases without being rebuilt.
import { onMounted, ref, watchEffect } from 'vue'

const version = __DOCS_VERSION__
const stableUrl = `${__SITE_URL__}/stable/`
const message = ref(version === 'dev' ? 'This is the development version.' : '')
const stable = ref<string | null>(null)

onMounted(async () => {
  // The space for the banner is reserved through a class on <html> (custom.css).
  watchEffect(() => {
    document.documentElement.classList.toggle('has-version-banner', message.value !== '')
  })
  if (version === 'root' || version === 'stable') return
  try {
    const response = await fetch(`${__SITE_URL__}/versions.json`)
    stable.value = ((await response.json()) as { stable: string | null }).stable
    if (version !== 'dev' && stable.value !== null && stable.value !== version) {
      message.value = `Version ${version} is not the latest release.`
    }
  } catch {
    // Offline or local preview: keep what is already shown.
  }
})
</script>

<template>
  <div v-if="message" class="version-banner" role="note">
    {{ message }}
    <a v-if="stable" :href="stableUrl">Read the {{ stable }} documentation</a>
  </div>
</template>
