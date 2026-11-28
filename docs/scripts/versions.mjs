// Released documentation versions, derived from git tags (vX.Y.Z), newest first.
// Pre-releases (a, b, rc, dev) do not get their own documentation version.
import { execFileSync } from 'node:child_process'

function finalReleases() {
  let tags = ''
  try {
    tags = execFileSync('git', ['tag', '--list', 'v*'], { encoding: 'utf8' })
  } catch {
    return []
  }
  return tags
    .split(/\r?\n/)
    .map((tag) => /^v(\d+)\.(\d+)\.(\d+)$/.exec(tag.trim()))
    .filter(Boolean)
    .map((match) => match.slice(1, 4).map(Number))
}

// The newest final release, such as '0.1.0', or undefined before the first one.
export function latestRelease() {
  const [newest] = finalReleases().sort((a, b) => b[0] - a[0] || b[1] - a[1] || b[2] - a[2])
  return newest?.join('.')
}

export function releaseVersions() {
  const minors = new Set()
  for (const [major, minor] of finalReleases()) minors.add(`${major}.${minor}`)
  const key = (version) => version.split('.').map(Number)
  return [...minors].sort((a, b) => {
    const [a1, a2] = key(a)
    const [b1, b2] = key(b)
    return b1 - a1 || b2 - a2
  })
}
