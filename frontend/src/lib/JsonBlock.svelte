<script>
  let { label = "JSON", value } = $props();
  let text = $derived(JSON.stringify(value, null, 2));
  let copied = $state(false);

  async function copy(e) {
    e.preventDefault();
    try { await navigator.clipboard?.writeText(text); copied = true; setTimeout(() => (copied = false), 1200); } catch { /* no clipboard */ }
  }
</script>

<details class="mt-2">
  <summary class="text-xs text-muted">
    {label}
    <button type="button" class="btn-ghost ml-1" onclick={copy}>{copied ? "copied" : "copy"}</button>
  </summary>
  <pre class="json">{text}</pre>
</details>
