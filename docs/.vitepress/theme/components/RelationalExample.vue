<script setup lang="ts">
// Three small sheets that follow one customer (coral) from its rows to a
// feature (eucalyptus). Each sheet keeps its natural width, so two-column
// tables never stretch across the page.
</script>

<template>
  <figure class="relations">
    <div class="flow">
      <div class="inputs">
        <div class="sheet">
          <p class="head"><span class="name">customers</span><span class="meta">entity</span></p>
          <table>
            <thead><tr><th scope="col"><span class="key" title="primary key">PK</span>customer_id</th><th scope="col">country</th></tr></thead>
            <tbody>
              <tr class="sample"><th scope="row">c07</th><td>CO</td></tr>
              <tr><th scope="row">c12</th><td>MX</td></tr>
            </tbody>
          </table>
        </div>
        <span class="link" aria-hidden="true"><span class="label">1 → n</span></span>
        <div class="sheet">
          <p class="head"><span class="name">orders</span><span class="meta">related</span></p>
          <table>
            <thead><tr><th scope="col"><span class="key fk" title="foreign key">FK</span>customer_id</th><th scope="col">amount</th></tr></thead>
            <tbody>
              <tr class="sample"><th scope="row">c07</th><td>24</td></tr>
              <tr><th scope="row">c12</th><td>42</td></tr>
              <tr class="sample"><th scope="row">c07</th><td>36</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      <div class="op" aria-hidden="true"><code>mean(orders.amount) per customer</code></div>
      <div class="sheet features">
        <p class="head"><span class="name">features</span><span class="meta">one row per customer</span></p>
        <table>
          <thead><tr><th scope="col">customer_id</th><th scope="col">mean_amount</th></tr></thead>
          <tbody>
            <tr class="sample"><th scope="row">c07</th><td>30</td></tr>
            <tr><th scope="row">c12</th><td>42</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    <figcaption>For customer <b>c07</b>, the mean order amount is (24 + 36) / 2 = <b>30</b>.</figcaption>
  </figure>
</template>

<style scoped>
.relations { margin: 1.5rem 0; }
.flow {
  display: grid;
  justify-items: center;
  padding: 1.2rem 1rem 1.3rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  background: var(--vp-c-bg-alt);
}
.inputs { display: flex; align-items: flex-start; justify-content: center; gap: .5rem; width: 100%; }
.sheet { flex: 0 1 15rem; min-width: 0; width: 15rem; max-width: 100%; }
.head { display: flex; align-items: baseline; justify-content: space-between; gap: .5rem; margin: 0 0 .45rem !important; padding: 0 .15rem; }
.name { color: var(--sl-ink); font: 400 1.2rem/1 var(--sl-display); }
.meta { color: var(--vp-c-text-3); font: 500 .6rem/1 var(--vp-font-family-mono); letter-spacing: .05em; text-transform: uppercase; white-space: nowrap; }
.relations table {
  display: table !important;
  width: 100%;
  margin: 0 !important;
  border: 1px solid color-mix(in srgb, var(--sl-ink) 22%, transparent);
  border-collapse: separate;
  border-spacing: 0;
  border-radius: 10px;
  overflow: hidden;
  background: var(--sl-paper);
  font: .8rem/1.4 var(--vp-font-family-mono);
  font-variant-numeric: tabular-nums;
}
.relations tr { background: transparent !important; }
.relations th, .relations td {
  padding: .42rem .7rem !important;
  border: 0 !important;
  border-bottom: 1px solid var(--vp-c-divider) !important;
  background: transparent;
  font-weight: 400;
  text-align: left;
  white-space: nowrap;
}
.relations tbody tr:last-child th, .relations tbody tr:last-child td { border-bottom: 0 !important; }
.relations thead th { background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font-size: .68rem; }
.relations th:last-child, .relations td:last-child { text-align: right; }
.key {
  display: inline-block;
  margin-right: .35rem;
  padding: 0 .25rem;
  border: 1px solid var(--sl-ink);
  border-radius: 3px;
  color: var(--sl-ink);
  font: 600 .55rem/1.35 var(--vp-font-family-mono);
  vertical-align: 1px;
}
.key.fk { border-style: dashed; }
.relations .sample th, .relations .sample td { background: color-mix(in srgb, var(--sl-sample) 9%, transparent); }
.relations .sample th { box-shadow: inset 3px 0 var(--sl-sample); color: var(--sl-ink); font-weight: 700; }
.features table { border-color: var(--sl-pattern); }
.features thead th { background: color-mix(in srgb, var(--sl-pattern) 14%, var(--sl-paper)); color: var(--sl-ink); }
.features .sample td { color: var(--sl-ink); font-weight: 700; }

.link { flex: 0 0 auto; display: grid; justify-items: center; gap: .3rem; margin-top: 3.2rem; color: var(--vp-c-text-3); }
.link::before { content: ''; width: 1.8rem; border-top: 1.5px dashed color-mix(in srgb, var(--sl-ink) 50%, transparent); }
.label { font: 600 .6rem/1 var(--vp-font-family-mono); }
.op { display: grid; justify-items: center; padding: .35rem 0 .55rem; }
.op::before, .op::after { content: ''; height: .8rem; border-left: 2px solid var(--sl-sample); }
.op::after { height: .55rem; border-left-width: 0; border-top: 6px solid var(--sl-sample); border-inline: 5px solid transparent; }
.op code {
  padding: .2rem .55rem !important;
  border: 1px solid var(--sl-sample);
  border-radius: 999px;
  background: var(--sl-paper) !important;
  color: var(--sl-sample) !important;
  font-size: .68rem !important;
}
.relations figcaption { margin-top: .9rem; color: var(--vp-c-text-2); font-size: .875rem; }
.relations figcaption b { color: var(--sl-ink); }

@media (max-width: 560px) {
  .inputs { flex-direction: column; align-items: center; }
  .sheet { flex: none; width: 100%; }
  .link { margin-top: 0; }
  .link::before { width: 0; height: 1rem; border-top: 0; border-left: 1.5px dashed color-mix(in srgb, var(--sl-ink) 50%, transparent); }
}
</style>
