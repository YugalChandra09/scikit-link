import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const api = new URL('../.vitepress/dist/_site/dev/api/', import.meta.url)

test('each public plotting display can be reached from the API overview', () => {
  const overview = readFileSync(new URL('index.html', api), 'utf8')
  const plotting = readFileSync(new URL('sklink.plotting.html', api), 'utf8')
  const displays = [...plotting.matchAll(/\bid="(sklink\.plotting\.\w+)"/g)]
  assert.ok(displays.length, 'expected plotting classes on the module page')
  for (const [, id] of displays) {
    assert.ok(overview.includes(`href="./sklink.plotting#${id}"`), `missing index entry for ${id}`)
  }
})
