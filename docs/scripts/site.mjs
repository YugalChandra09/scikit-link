// Runs VitePress for one or more documentation versions.
//
//   node scripts/site.mjs dev [version]
//   node scripts/site.mjs build [version ...] [--assemble]
//   node scripts/site.mjs preview
//
// A version is `root` (landing page and blog), `dev`, `stable` or `X.Y`.
// Without arguments the version comes from DOCS_VERSION and defaults to `dev`.
// `--assemble` copies the builds into .vitepress/dist/_site with the same layout
// as the published site, so `preview` can serve all of them together.
import { spawnSync } from 'node:child_process'
import { cpSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { releaseVersions } from './versions.mjs'

const DOCS = join(dirname(fileURLToPath(import.meta.url)), '..')
const DIST = join(DOCS, '.vitepress', 'dist')
const VITEPRESS = join(DOCS, 'node_modules', 'vitepress', 'bin', 'vitepress.js')

function vitepress(command, version, extra = []) {
  const result = spawnSync(process.execPath, [VITEPRESS, command, ...extra], {
    cwd: DOCS,
    stdio: 'inherit',
    env: { ...process.env, DOCS_VERSION: version },
  })
  if (result.status !== 0) process.exit(result.status ?? 1)
}

// Files of the landing site that depend on which versions have been released.
function writeRootPublicFiles() {
  const site = (process.env.DOCS_SITE_URL ?? 'https://scikit-link.rodrigo-arenas.com').replace(/\/$/, '')
  const versions = releaseVersions()
  const publicDir = join(DOCS, 'site', 'public')
  mkdirSync(publicDir, { recursive: true })

  // Root and versioned builds each have their own public directory.
  cpSync(join(DOCS, 'content', 'public', 'brand'), join(publicDir, 'brand'), { recursive: true })

  const payload = { stable: versions[0] ?? null, versions }
  writeFileSync(join(publicDir, 'versions.json'), `${JSON.stringify(payload, null, 2)}\n`)

  // The canonical docs: stable once a release exists, the development docs before.
  const sitemaps = [`${site}/sitemap.xml`, `${site}/${versions.length ? 'stable' : 'dev'}/sitemap.xml`]
  // Search engines and AI assistants are welcome; naming the assistant crawlers
  // makes the intent explicit for operators that default to opting out.
  const crawlers = ['GPTBot', 'OAI-SearchBot', 'ClaudeBot', 'Claude-SearchBot', 'PerplexityBot', 'Google-Extended']
  const robots = [
    'User-agent: *',
    'Allow: /',
    '',
    ...crawlers.flatMap((agent) => [`User-agent: ${agent}`, 'Allow: /', '']),
    ...sitemaps.map((url) => `Sitemap: ${url}`),
  ]
  writeFileSync(join(publicDir, 'robots.txt'), `${robots.join('\n')}\n`)
}

const [command = 'build', ...rest] = process.argv.slice(2)
const assemble = rest.includes('--assemble')
const requested = rest.filter((arg) => !arg.startsWith('--'))
const versions = requested.length ? requested : [process.env.DOCS_VERSION ?? 'dev']

if (command === 'dev') {
  if (versions[0] === 'root') writeRootPublicFiles()
  vitepress('dev', versions[0])
} else if (command === 'build') {
  for (const version of versions) {
    if (version === 'root') writeRootPublicFiles()
    vitepress('build', version)
  }
  if (assemble) {
    const site = join(DIST, '_site')
    rmSync(site, { recursive: true, force: true })
    mkdirSync(site, { recursive: true })
    for (const version of versions) {
      cpSync(join(DIST, version), version === 'root' ? site : join(site, version), {
        recursive: true,
      })
    }
    console.log(`Assembled ${versions.join(', ')} into ${site}`)
  }
} else if (command === 'preview') {
  // Serve the assembled site exactly as it is published.
  vitepress('preview', 'root', ['--port', '4173'])
} else {
  console.error(`Unknown command: ${command}`)
  process.exit(1)
}
