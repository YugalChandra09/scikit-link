// Released documentation versions, derived from git tags (vX.Y.Z), newest first.
// Pre-releases (a, b, rc, dev) do not get their own documentation version.
import { execFileSync } from 'node:child_process'

export function releaseVersions() {
  let tags = ''
  try {
    tags = execFileSync('git', ['tag', '--list', 'v*'], { encoding: 'utf8' })
  } catch {
    return []
  }
  const minors = new Set()
  for (const tag of tags.split(/\r?\n/)) {
    const match = /^v(\d+)\.(\d+)\.(\d+)$/.exec(tag.trim())
    if (match) minors.add(`${match[1]}.${match[2]}`)
  }
  const key = (version) => version.split('.').map(Number)
  return [...minors].sort((a, b) => {
    const [a1, a2] = key(a)
    const [b1, b2] = key(b)
    return b1 - a1 || b2 - a2
  })
}
