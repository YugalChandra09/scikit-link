import { h } from 'vue'
import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import BlogIndex from './components/BlogIndex.vue'
import HeroDiagram from './components/HeroDiagram.vue'
import VersionBanner from './components/VersionBanner.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      'layout-top': () => h(VersionBanner),
      'home-hero-image': () => h(HeroDiagram),
    })
  },
  enhanceApp({ app }) {
    app.component('BlogIndex', BlogIndex)
  },
} satisfies Theme
