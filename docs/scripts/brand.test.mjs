// Run against the assembled site so a broken /dev/ asset cannot resolve at /.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const site = new URL('../.vitepress/dist/_site/', import.meta.url)
test('the landing page introduces the project with its headline', () => {
  const html = readFileSync(new URL('index.html', site), 'utf8')
  assert.ok(/<div class="atlas-intro-copy">\s*<h1\b/.test(html), 'expected the headline first in the hero')
})

for (const page of ['index.html', 'dev/getting-started/installation.html']) {
  test(`the navigation and favicon share the compact mark on ${page}`, () => {
    const html = readFileSync(new URL(page, site), 'utf8')
    const icon = html.match(/<link\b[^>]*rel="icon"[^>]*>/)?.[0].match(/href="([^"]+)"/)?.[1]
    const logo = html.match(/<img\b[^>]*class="[^"]*\blogo\b[^"]*"[^>]*>/)?.[0]
    assert.ok(icon, 'missing favicon')
    const brand = (page.startsWith('dev/') ? '/dev/' : '/') + 'brand/'
    assert.equal(icon, brand + 'atlas-mark.svg')
    // The navigation shows a static variant of the mark for the site's theme.
    assert.match(logo?.match(/src="([^"]+)"/)?.[1] ?? '', new RegExp(`^${brand}atlas-mark-(light|dark)\\.svg$`))
    for (const file of ['atlas-mark.svg', 'atlas-mark-light.svg', 'atlas-mark-dark.svg']) {
      assert.match(readFileSync(new URL((brand + file).slice(1), site), 'utf8'), /<svg\b/)
    }
  })
}

for (const [page, file] of [['index.html', '/brand/atlas-latente-light.svg'], ['index.html', '/brand/atlas-latente-dark.svg'], ['dev/development/visual-identity.html', '/dev/brand/atlas-latente.svg']]) {
  test(`the full illustration ${file} is displayed on ${page}`, () => {
    const html = readFileSync(new URL(page, site), 'utf8')
    const art = file
    assert.ok([...html.matchAll(/<img\b[^>]*>/g)].some(([img]) => img.includes(`src="${art}"`)))
    assert.match(readFileSync(new URL(art.slice(1), site), 'utf8'), /<svg\b/)
  })
}
