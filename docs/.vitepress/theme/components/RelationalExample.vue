<template>
  <figure class="relations">
    <div class="sheets">
      <table>
        <caption>customers</caption>
        <thead><tr><th scope="col">customer_id</th><th scope="col">country</th></tr></thead>
        <tbody>
          <tr class="sample"><th scope="row">c07</th><td>CO</td></tr>
          <tr><th scope="row">c12</th><td>MX</td></tr>
        </tbody>
      </table>
      <table>
        <caption>orders</caption>
        <thead><tr><th scope="col">customer_id</th><th scope="col">amount</th></tr></thead>
        <tbody>
          <tr class="sample"><th scope="row">c07</th><td>24</td></tr>
          <tr><th scope="row">c12</th><td>42</td></tr>
          <tr class="sample"><th scope="row">c07</th><td>36</td></tr>
        </tbody>
      </table>
      <table class="features">
        <caption>features</caption>
        <thead><tr><th scope="col">customer_id</th><th scope="col">mean_amount</th></tr></thead>
        <tbody>
          <tr class="sample"><th scope="row">c07</th><td>30</td></tr>
          <tr><th scope="row">c12</th><td>42</td></tr>
        </tbody>
      </table>
    </div>
    <figcaption>For customer <b>c07</b>, the mean order amount is (24 + 36) / 2 = <b>30</b>.</figcaption>
  </figure>
</template>

<style scoped>
.relations { container-type: inline-size; margin: 1.5rem 0; }
.sheets { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.4rem; align-items: start; }
.relations table {
  display: table;
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  font: .82rem/1.5 var(--vp-font-family-mono);
  font-variant-numeric: tabular-nums;
}
.relations caption {
  padding: 0 0 .65rem;
  text-align: left;
  color: var(--sl-ink);
  font-weight: 600;
  font-size: 1rem;
}
.relations tr, .relations th, .relations td {
  background: transparent;
  border: 0;
  border-bottom: 1px solid var(--vp-c-divider);
  text-align: left;
}
.relations th, .relations td { padding: .52rem .4rem; font-weight: 400; }
.relations thead th { background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font-size: .75rem; }
.relations th:last-child, .relations td:last-child { text-align: right; }
.relations .sample th { box-shadow: inset 3px 0 var(--sl-sample); font-weight: 700; padding-left: .72rem; }
.features caption { color: var(--vp-c-brand-1); }
.features thead { border-top: 2px solid var(--sl-pattern); }
.relations figcaption { margin-top: 1.1rem; color: var(--vp-c-text-2); font-size: .875rem; }
.relations figcaption b { color: var(--sl-ink); }

@container (max-width: 40rem) {
  .sheets { grid-template-columns: 1fr; gap: 1.35rem; }
}
</style>
