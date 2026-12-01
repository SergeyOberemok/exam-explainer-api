<script>
  import { draw } from "./mermaid.js";
  import { ui } from "./state.svelte.js";

  let { source } = $props();
  let svg = $state("");
  let error = $state("");
  let pending = $state(false);

  // Redraws when the source or the theme changes; a stale answer is dropped.
  $effect(() => {
    const src = source;
    const theme = ui.theme;
    if (!src) return;
    let current = true;
    pending = true;
    error = "";
    draw(src, theme)
      .then((out) => { if (current) { svg = out; pending = false; } })
      .catch((err) => { if (current) { error = err.message || String(err); pending = false; } });
    return () => { current = false; };
  });
</script>

{#if !source}
  <div class="empty">no diagram</div>
{:else if error}
  <div class="error">mermaid: {error}</div>
  <pre class="json">{source}</pre>
{:else}
  <div class="overflow-x-auto rounded-md border border-line bg-panel p-2">
    {#if pending && !svg}<span class="muted">drawing…</span>{/if}
    <!-- Mermaid's own sanitized SVG (securityLevel "strict"); it follows the page theme. -->
    {@html svg}
  </div>
{/if}
