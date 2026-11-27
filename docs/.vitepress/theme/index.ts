import { h } from 'vue'
import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import BlogIndex from './components/BlogIndex.vue'
import VersionBanner from './components/VersionBanner.vue'
import VersionSwitcher from './components/VersionSwitcher.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      'layout-top': () => h(VersionBanner),
      'nav-bar-content-after': () => h(VersionSwitcher),
      'nav-screen-content-after': () => h(VersionSwitcher, { screen: true }),
    })
  },
  enhanceApp({ app }) {
    app.component('BlogIndex', BlogIndex)
  },
} satisfies Theme
