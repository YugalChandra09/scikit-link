import { existsSync, readdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, type DefaultTheme, type HeadConfig } from 'vitepress'
import llmstxt from 'vitepress-plugin-llms'
import { releaseVersions } from '../scripts/versions.mjs'

// One VitePress project, several builds. DOCS_VERSION selects what is built:
//   root    landing page and blog, from site/, published at /
//   dev     documentation of the main branch, from content/, published at /dev/
//   stable  documentation of the latest release, published at /stable/
//   X.Y     the same release, frozen at /X.Y/
const VERSION = process.env.DOCS_VERSION ?? 'dev'
const IS_ROOT = VERSION === 'root'
const IS_PREVIEW = process.argv.includes('preview')
const SITE = (process.env.DOCS_SITE_URL ?? 'https://scikit-link.rodrigo-arenas.com').replace(/\/$/, '')
const BASE = IS_ROOT ? '/' : `/${VERSION}/`
const REPOSITORY = 'https://github.com/rodrigo-arenas/scikit-link'
const DESCRIPTION =
  'Machine learning on multiple related tables in Python: scikit-learn estimators, readable relational features and leakage-safe cross-validation.'
const GA_TAG = process.env.GOOGLE_ANALYTICS_TAG
const DOCS_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..')

const released = releaseVersions()
// Until the first release exists, "the docs" are the development docs.
const DOCS_HOME = `${SITE}/${released.length ? 'stable' : 'dev'}/`
// Only one copy of each page is indexed: the landing site and the stable docs.
const INDEXABLE = IS_ROOT || VERSION === 'stable'
// Pages of a numbered version point search engines at their stable counterpart.
const CANONICAL_BASE = /^\d+\.\d+$/.test(VERSION) ? '/stable/' : BASE

// Links to another build are full URLs opened in the same tab: the client router
// only knows the pages of its own build.
const crossLink = (text: string, link: string) => ({ text, link, target: '_self', rel: '', noIcon: true })

const versionMenu: DefaultTheme.NavItemWithChildren = {
  text: VERSION === 'stable' && released.length ? `${released[0]} (stable)` : VERSION,
  items: [
    ...released.map((version, index) =>
      crossLink(
        index === 0 ? `${version} (stable)` : version,
        `${SITE}/${index === 0 ? 'stable' : version}/`,
      ),
    ),
    crossLink('dev', `${SITE}/dev/`),
  ],
}

function apiSidebarItems(): DefaultTheme.SidebarItem[] {
  const directory = join(DOCS_ROOT, 'content', 'api')
  if (!existsSync(directory)) return []
  return readdirSync(directory)
    .filter((file) => file.startsWith('sklink') && file.endsWith('.md'))
    .sort()
    .map((file) => file.replace(/\.md$/, ''))
    .map((name) => ({ text: name, link: `/api/${name}` }))
}

const docsSidebar: DefaultTheme.SidebarItem[] = [
  {
    text: 'Getting started',
    items: [
      { text: 'Overview', link: '/' },
      { text: 'Installation', link: '/getting-started/installation' },
    ],
  },
  {
    text: 'API reference',
    items: [{ text: 'Overview', link: '/api/' }, ...apiSidebarItems()],
  },
  {
    text: 'Development',
    items: [
      { text: 'Contributing', link: '/development/contributing' },
      { text: 'Visual identity', link: '/development/visual-identity' },
    ],
  },
  { text: 'Release notes', link: '/release-notes' },
]

const analyticsHead: HeadConfig[] = GA_TAG
  ? [
      ['script', { async: '', src: `https://www.googletagmanager.com/gtag/js?id=${GA_TAG}` }],
      [
        'script',
        {},
        `window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}gtag('js',new Date());gtag('config','${GA_TAG}');`,
      ],
    ]
  : []

const softwareJsonLd = {
  '@context': 'https://schema.org',
  '@type': 'SoftwareSourceCode',
  name: 'scikit-link',
  description: DESCRIPTION,
  url: `${SITE}/`,
  codeRepository: REPOSITORY,
  programmingLanguage: 'Python',
  keywords: [
    'relational machine learning',
    'multi-table machine learning',
    'scikit-learn',
    'feature engineering',
    'deep feature synthesis',
    'relational decision tree',
  ].join(', '),
  license: 'https://opensource.org/license/mit',
  author: { '@type': 'Person', name: 'Rodrigo Arenas', url: 'https://rodrigo-arenas.com' },
}

function pagePath(relativePath: string) {
  return relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')
}

export default defineConfig({
  lang: 'en-US',
  title: 'scikit-link',
  titleTemplate: IS_ROOT ? ':title | scikit-link' : `:title | scikit-link ${VERSION}`,
  description: DESCRIPTION,
  base: BASE,
  srcDir: IS_ROOT ? 'site' : 'content',
  // `preview` serves the assembled site (see scripts/site.mjs).
  outDir: join('.vitepress', 'dist', IS_PREVIEW ? '_site' : VERSION),
  cleanUrls: true,
  lastUpdated: true,
  sitemap: INDEXABLE ? { hostname: `${SITE}${BASE}` } : undefined,
  // Doctest sessions in docstrings are fenced as `pycon`.
  markdown: { languageAlias: { pycon: 'python' } },

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${BASE}brand/atlas-mark.svg` }],
    ['meta', { name: 'theme-color', content: '#ffffff', media: '(prefers-color-scheme: light)' }],
    ['meta', { name: 'theme-color', content: '#212127', media: '(prefers-color-scheme: dark)' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:site_name', content: 'scikit-link' }],
    ['meta', { name: 'twitter:card', content: 'summary' }],
    ...(INDEXABLE ? [] : ([['meta', { name: 'robots', content: 'noindex, follow' }]] as HeadConfig[])),
    ...(IS_ROOT
      ? ([['script', { type: 'application/ld+json' }, JSON.stringify(softwareJsonLd)]] as HeadConfig[])
      : []),
    // The development banner is known at build time: reserve its space before paint.
    ...(VERSION === 'dev'
      ? ([['script', {}, "document.documentElement.classList.add('has-version-banner')"]] as HeadConfig[])
      : []),
    ...analyticsHead,
  ],

  transformHead({ pageData }) {
    if (pageData.isNotFound) return []
    const path = pagePath(pageData.relativePath)
    const title = pageData.title ? `${pageData.title} | scikit-link` : 'scikit-link'
    return [
      ['link', { rel: 'canonical', href: `${SITE}${CANONICAL_BASE}${path}` }],
      ['meta', { property: 'og:url', content: `${SITE}${BASE}${path}` }],
      ['meta', { property: 'og:title', content: title }],
      ['meta', { property: 'og:description', content: pageData.description || DESCRIPTION }],
    ]
  },

  themeConfig: {
    docsHome: DOCS_HOME,
    logo: '/brand/atlas-mark.svg',
    siteTitle: 'scikit-link',
    nav: IS_ROOT
      ? [
          crossLink('Documentation', DOCS_HOME),
          { text: 'Relational ML', link: '/relational-machine-learning' },
          { text: 'Compare', link: '/compare/', activeMatch: '/compare/' },
          { text: 'Roadmap', link: '/roadmap' },
          { text: 'Blog', link: '/blog/' },
        ]
      : [
          { text: 'Guide', link: '/getting-started/installation', activeMatch: '/getting-started/' },
          { text: 'API', link: '/api/', activeMatch: '/api/' },
          { text: 'Release notes', link: '/release-notes' },
          crossLink('Compare', `${SITE}/compare/`),
          crossLink('Roadmap', `${SITE}/roadmap`),
          crossLink('Blog', `${SITE}/blog/`),
          versionMenu,
        ],
    sidebar: IS_ROOT ? undefined : docsSidebar,
    socialLinks: [{ icon: 'github', link: REPOSITORY }],
    search: { provider: 'local' },
    outline: { level: [2, 3] },
    editLink: {
      pattern: `${REPOSITORY}/edit/main/docs/${IS_ROOT ? 'site' : 'content'}/:path`,
      text: 'Edit this page on GitHub',
    },
    footer: {
      message: 'Released under the MIT License.',
      copyright: 'Copyright © 2026 Rodrigo Arenas',
    },
  },

  vite: {
    define: {
      __DOCS_VERSION__: JSON.stringify(VERSION),
      __SITE_URL__: JSON.stringify(SITE),
    },
    // llms.txt and llms-full.txt of the stable docs, for assistants that read the site.
    plugins: VERSION === 'stable' ? [llmstxt()] : [],
  },
})
