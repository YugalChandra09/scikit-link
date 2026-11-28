// Tells search engines that take part in IndexNow (Bing, Yandex, Naver, Seznam
// and others) which pages a deployment added, changed or removed.
//
//   node scripts/indexnow.mjs plan DIST OUT     compare the built sitemaps in DIST
//                                               with the live ones, write the URLs
//                                               that changed to the JSON file OUT
//   node scripts/indexnow.mjs key DIR           write the key file into DIR
//   node scripts/indexnow.mjs submit OUT        wait until the key file is online,
//                                               then submit the URLs listed in OUT
//
// The key comes from the INDEXNOW_KEY environment variable and is never printed
// or committed. IndexNow verifies it by reading https://<host>/<key>.txt, so the
// key is public once deployed: keeping it out of the repository only means it
// can be rotated by changing the secret. Without INDEXNOW_KEY every command does
// nothing, so forks and local builds are unaffected.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const SITE = (process.env.DOCS_SITE_URL ?? 'https://scikit-link.rodrigo-arenas.com').replace(/\/$/, '')
const ENDPOINT = 'https://api.indexnow.org/indexnow'
const KEY = process.env.INDEXNOW_KEY ?? ''
// Builds whose pages are canonical and listed in a sitemap (see config.ts).
const SITEMAPS = [
  ['root', ''],
  ['dev', 'dev/'],
  ['stable', 'stable/'],
]
const MAX_URLS = 10_000 // per request, from the IndexNow documentation
const KEY_WAIT_MS = 15 * 60_000 // GitHub Pages usually deploys within minutes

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

async function liveSitemap(prefix) {
  let response
  try {
    response = await fetch(`${SITE}/${prefix}sitemap.xml`, { redirect: 'follow' })
  } catch {
    return undefined
  }
  if (response.status === 404) return new Map() // first deployment of this build
  return response.ok ? parseSitemap(await response.text()) : undefined
}

async function plan(dist, out) {
  const urls = new Set()
  for (const [build, prefix] of SITEMAPS) {
    const file = join(dist, build, 'sitemap.xml')
    if (!existsSync(file)) continue
    const built = parseSitemap(readFileSync(file, 'utf8'))
    const live = await liveSitemap(prefix)
    if (!live) {
      writeFileSync(out, '[]\n')
      warn(`could not read the live ${prefix}sitemap.xml; nothing will be submitted.`)
    }
    for (const [url, lastmod] of built) if (live.get(url) !== lastmod) urls.add(url) // new or changed
    for (const url of live.keys()) if (!built.has(url)) urls.add(url) // removed: now a 404
  }
  const list = [...urls].filter((url) => url.startsWith(`${SITE}/`)).sort()
  writeFileSync(out, `${JSON.stringify(list, null, 2)}\n`)
  console.log(`indexnow: ${list.length} URL(s) to submit.`)
}

async function waitForKeyFile() {
  const url = `${SITE}/${KEY}.txt`
  const deadline = Date.now() + KEY_WAIT_MS
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url, { cache: 'no-store' })
      if (response.ok && (await response.text()).trim() === KEY) return
    } catch {
      // Not online yet; try again.
    }
    await new Promise((resolve) => setTimeout(resolve, 30_000))
  }
  warn('the key file did not come online in time; nothing was submitted.')
}

async function submit(out) {
  if (!existsSync(out)) return console.log('indexnow: no plan, nothing to submit.')
  const urls = JSON.parse(readFileSync(out, 'utf8'))
  if (!urls.length) return console.log('indexnow: no changed URLs.')
  await waitForKeyFile()
  const host = new URL(SITE).host
  for (let start = 0; start < urls.length; start += MAX_URLS) {
    const urlList = urls.slice(start, start + MAX_URLS)
    const response = await fetch(ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
      body: JSON.stringify({ host, key: KEY, keyLocation: `${SITE}/${KEY}.txt`, urlList }),
    })
    // 200: received; 202: received, key check pending. Anything else is reported
    // without the request body, which holds the key.
    if (response.status !== 200 && response.status !== 202) {
      warn(`submission rejected with HTTP ${response.status}.`)
    }
    console.log(`indexnow: submitted ${urlList.length} URL(s), HTTP ${response.status}.`)
  }
}

const [command, ...args] = process.argv.slice(2)
checkKey()
if (command === 'plan' && args.length === 2) await plan(args[0], args[1])
else if (command === 'key' && args.length === 1) writeFileSync(join(args[0], `${KEY}.txt`), KEY)
else if (command === 'submit' && args.length === 1) await submit(args[0])
else fail('usage: indexnow.mjs plan DIST OUT | key DIR | submit OUT')
