// Tells search engines that take part in IndexNow (Bing, Yandex, Naver, Seznam
// and others) which pages a deployment added, changed or removed.
//
//   node scripts/indexnow.mjs plan DIST OUT     compare the built sitemaps in DIST
//                                               with the live ones, write the URLs
//                                               that changed to the JSON file OUT
//   node scripts/indexnow.mjs key DIR           write the key file into DIR
//   node scripts/indexnow.mjs submit OUT        wait until this deployment is online,
//                                               then submit the URLs listed in OUT
//
// The key comes from the INDEXNOW_KEY environment variable and is never printed
// or committed. IndexNow verifies it by reading https://<host>/<key>.txt, so the
// key is public once deployed: keeping it out of the repository only means it
// can be rotated by changing the secret. Without INDEXNOW_KEY every command does
// nothing, so forks and local builds are unaffected. INDEXNOW_ENDPOINT overrides
// the endpoint, for testing against a local server.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const SITE = (process.env.DOCS_SITE_URL ?? 'https://scikit-link.rodrigo-arenas.com').replace(/\/$/, '')
const ENDPOINT = process.env.INDEXNOW_ENDPOINT ?? 'https://api.indexnow.org/indexnow'
const KEY = process.env.INDEXNOW_KEY ?? ''
// Builds whose pages are canonical and listed in a sitemap (see config.ts).
const SITEMAPS = [
  ['root', ''],
  ['dev', 'dev/'],
  ['stable', 'stable/'],
]
const MAX_URLS = 10_000 // per request, from the IndexNow documentation
const DEPLOY_WAIT_MS = 15 * 60_000 // GitHub Pages usually deploys within minutes

function fail(message) {
  console.error(`indexnow: ${message}`)
  process.exit(1)
}

// IndexNow only speeds up discovery; the sitemaps remain the source of truth.
// A problem with it is reported as a warning and never fails a deployment.
function warn(message) {
  console.log(`::warning title=IndexNow::${message}`)
  process.exit(0)
}

function checkKey() {
  if (!KEY) {
    console.log('indexnow: INDEXNOW_KEY is not set, nothing to do.')
    process.exit(0)
  }
  // 8 to 128 characters: letters, digits and dashes.
  if (!/^[A-Za-z0-9-]{8,128}$/.test(KEY)) warn('INDEXNOW_KEY must be 8 to 128 letters, digits or dashes; nothing was done.')
}

// url -> lastmod (empty when the sitemap gives none).
function parseSitemap(xml) {
  const entries = new Map()
  for (const [, block] of xml.matchAll(/<url>([\s\S]*?)<\/url>/g)) {
    const loc = block.match(/<loc>\s*([^<\s]+)\s*<\/loc>/)?.[1]
    if (loc) entries.set(loc, block.match(/<lastmod>\s*([^<\s]+)\s*<\/lastmod>/)?.[1] ?? '')
  }
  return entries
}

const TIMEOUT = 30_000 // per request

// The body of a GET, or undefined when the request fails; 404 gives ''.
async function getText(url) {
  try {
    const response = await fetch(url, { cache: 'no-store', signal: AbortSignal.timeout(TIMEOUT) })
    if (response.status === 404) return ''
    return response.ok ? await response.text() : undefined
  } catch {
    return undefined
  }
}

const sameEntries = (a, b) => a.size === b.size && [...a].every(([url, lastmod]) => b.get(url) === lastmod)

async function plan(dist, out) {
  const urls = new Set()
  const sitemaps = {}
  for (const [build, prefix] of SITEMAPS) {
    const file = join(dist, build, 'sitemap.xml')
    if (!existsSync(file)) continue
    const builtXml = readFileSync(file, 'utf8')
    const built = parseSitemap(builtXml)
    const liveXml = await getText(`${SITE}/${prefix}sitemap.xml`)
    if (liveXml === undefined) warn(`could not read the live ${prefix}sitemap.xml; nothing will be submitted.`)
    const live = parseSitemap(liveXml) // '' on the first deployment of this build
    for (const [url, lastmod] of built) if (live.get(url) !== lastmod) urls.add(url) // new or changed
    for (const url of live.keys()) if (!built.has(url)) urls.add(url) // removed: now a 404
    sitemaps[prefix] = builtXml
  }
  const list = [...urls].filter((url) => url.startsWith(`${SITE}/`)).sort()
  writeFileSync(out, `${JSON.stringify({ urls: list, sitemaps })}\n`)
  console.log(`indexnow: ${list.length} URL(s) to submit.`)
}

// Waits until GitHub Pages serves this deployment: the key file and every
// sitemap as built. Pages are deployed together, so the pages are online too.
async function waitForDeployment(sitemaps) {
  const deadline = Date.now() + DEPLOY_WAIT_MS
  while (Date.now() < deadline) {
    const key = await getText(`${SITE}/${KEY}.txt`)
    let online = key !== undefined && key.trim() === KEY
    for (const [prefix, xml] of Object.entries(sitemaps)) {
      if (!online) break
      const live = await getText(`${SITE}/${prefix}sitemap.xml`)
      online = live !== undefined && sameEntries(parseSitemap(live), parseSitemap(xml))
    }
    if (online) return
    await new Promise((resolve) => setTimeout(resolve, 30_000))
  }
  warn('the deployment did not come online in time; nothing was submitted.')
}

async function submit(out) {
  if (!existsSync(out)) return console.log('indexnow: no plan, nothing to submit.')
  const { urls, sitemaps } = JSON.parse(readFileSync(out, 'utf8'))
  if (!urls.length) return console.log('indexnow: no changed URLs.')
  await waitForDeployment(sitemaps)
  const host = new URL(SITE).host
  for (let start = 0; start < urls.length; start += MAX_URLS) {
    const urlList = urls.slice(start, start + MAX_URLS)
    let status
    try {
      const response = await fetch(ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json; charset=utf-8' },
        body: JSON.stringify({ host, key: KEY, keyLocation: `${SITE}/${KEY}.txt`, urlList }),
        signal: AbortSignal.timeout(TIMEOUT),
      })
      status = response.status
    } catch {
      warn('could not reach IndexNow; nothing more was submitted.')
    }
    // 200: received; 202: received, key check pending. Errors never print the
    // request, which holds the key.
    if (status !== 200 && status !== 202) warn(`submission rejected with HTTP ${status}.`)
    console.log(`indexnow: submitted ${urlList.length} URL(s), HTTP ${status}.`)
  }
}

async function main() {
  const [command, ...args] = process.argv.slice(2)
  checkKey()
  if (command === 'plan' && args.length === 2) await plan(args[0], args[1])
  else if (command === 'key' && args.length === 1) writeFileSync(join(args[0], `${KEY}.txt`), KEY)
  else if (command === 'submit' && args.length === 1) await submit(args[0])
  else fail('usage: indexnow.mjs plan DIST OUT | key DIR | submit OUT')
}

// Anything unexpected is a warning too: IndexNow must never block a deployment.
await main().catch((error) => warn(`unexpected ${error?.name ?? 'error'}; nothing was submitted.`))
