<script setup lang="ts">
// Feature matrix for the comparison page. Values: yes, no, partial, or a note.
type Cell = 'yes' | 'no' | 'partial' | string
const tools = ['scikit-link', 'Featuretools', 'getML community', 'skrub', 'Relational deep learning']
const rows: { label: string; cells: Cell[] }[] = [
  { label: 'scikit-learn estimator API', cells: ['yes', 'partial', 'no', 'yes', 'no'] },
  { label: 'Learns conditions inside aggregations', cells: ['yes', 'no', 'Paid editions', 'no', 'Implicitly'] },
  { label: 'Native relational trees and forests', cells: ['yes', 'no', 'Paid editions', 'no', 'no'] },
  { label: 'Readable features and rules', cells: ['yes', 'yes', 'yes', 'yes', 'no'] },
  { label: 'Runs on CPU without PyTorch', cells: ['yes', 'yes', 'yes', 'yes', 'no'] },
  { label: 'Windows and macOS without Docker', cells: ['yes', 'yes', 'no', 'yes', 'yes'] },
]
const symbol: Record<string, string> = { yes: '✓', no: '–', partial: '◐' }
const text: Record<string, string> = { yes: 'Yes', no: 'No', partial: 'Partial' }
</script>

<template>
  <div class="matrix" role="region" aria-label="Feature comparison" tabindex="0">
    <table>
      <thead>
        <tr>
          <th scope="col"><span class="visually-hidden">Capability</span></th>
          <th v-for="(tool, i) in tools" :key="tool" scope="col" :class="{ ours: i === 0 }">
            {{ tool }}<small v-if="i === 0">in development</small>
          </th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in rows" :key="row.label">
          <th scope="row">{{ row.label }}</th>
          <td v-for="(cell, i) in row.cells" :key="i" :class="{ ours: i === 0 }">
            <span v-if="symbol[cell]" :class="['mark', cell]" :title="text[cell]">
              <span aria-hidden="true">{{ symbol[cell] }}</span>
              <span class="visually-hidden">{{ text[cell] }}</span>
            </span>
            <span v-else class="note">{{ cell }}</span>
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.matrix { margin: 1.5rem 0 2rem; overflow-x: auto; border: 1px solid var(--vp-c-divider); border-radius: 14px; }
table { display: table; width: 100%; margin: 0; border: 0; border-collapse: collapse; border-radius: 0; font-size: .88rem; }
tr { border: 0; background: transparent !important; }
th, td { border: 0; border-bottom: 1px solid var(--vp-c-divider); padding: .85rem 1rem; text-align: center; vertical-align: middle; }
tbody tr:last-child th, tbody tr:last-child td { border-bottom: 0; }
thead th { background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font-size: .78rem; font-weight: 600; line-height: 1.3; }
thead th small { display: block; margin-top: .2rem; color: var(--vp-c-text-3); font: 500 .66rem/1 var(--vp-font-family-mono); text-transform: uppercase; letter-spacing: .05em; }
tbody th { text-align: left; font-weight: 500; color: var(--vp-c-text-1); min-width: 13rem; }
.ours { background: var(--vp-c-brand-soft) !important; }
thead .ours { color: var(--vp-c-brand-1); box-shadow: inset 0 3px var(--sl-pattern); }
.mark { display: inline-grid; place-items: center; width: 1.6rem; height: 1.6rem; border-radius: 50%; font-weight: 700; font-size: .85rem; }
.mark.yes { background: color-mix(in srgb, var(--sl-pattern) 12%, transparent); color: var(--vp-c-brand-1); }
.mark.no { color: var(--vp-c-text-3); }
.mark.partial { background: color-mix(in srgb, var(--sl-sample) 16%, transparent); color: var(--sl-sample); }
.note { display: inline-block; padding: .2rem .55rem; border-radius: 999px; background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font-size: .74rem; white-space: nowrap; }
.visually-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
</style>
