import { h } from 'vue'
import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import ApproachDiagram from './components/ApproachDiagram.vue'
import BenchmarkBoard from './components/BenchmarkBoard.vue'
import ReferenceResults from './components/ReferenceResults.vue'
import BlogIndex from './components/BlogIndex.vue'
import CompareMatrix from './components/CompareMatrix.vue'
import DocHeader from './components/DocHeader.vue'
import LeakageDiagram from './components/LeakageDiagram.vue'
import CutoffTimeline from './components/CutoffTimeline.vue'
import HorizonGap from './components/HorizonGap.vue'
import LinkGrid from './components/LinkGrid.vue'
import RelationalExample from './components/RelationalExample.vue'
import RoadmapTimeline from './components/RoadmapTimeline.vue'
import RuleTree from './components/RuleTree.vue'
import VersionBanner from './components/VersionBanner.vue'
import VersionSwitcher from './components/VersionSwitcher.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      'layout-top': () => h(VersionBanner),
      'doc-before': () => h(DocHeader),
      'nav-bar-content-after': () => h(VersionSwitcher),
      'nav-screen-content-after': () => h(VersionSwitcher, { screen: true }),
    })
  },
  enhanceApp({ app }) {
    // Figures and navigation blocks that Markdown pages use without importing.
    for (const [name, component] of Object.entries({
      ApproachDiagram,
      BenchmarkBoard,
      ReferenceResults,
      BlogIndex,
      CompareMatrix,
      LeakageDiagram,
      CutoffTimeline,
      HorizonGap,
      LinkGrid,
      RelationalExample,
      RoadmapTimeline,
      RuleTree,
    })) {
      app.component(name, component)
    }
  },
} satisfies Theme
