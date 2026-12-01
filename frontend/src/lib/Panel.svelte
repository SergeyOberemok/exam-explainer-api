<script>
  import Chip from "./Chip.svelte";
  import JsonBlock from "./JsonBlock.svelte";
  import { ui } from "./state.svelte.js";

  // value == null draws the panel as empty; the open state is kept per key across runs.
  let { id, title, source, value, children, json = true } = $props();
  let open = $derived(ui.openPanels[id] ?? true);
  let empty = $derived(value == null);
</script>

<details class="rounded-lg border border-line bg-panel" {open}
  ontoggle={(e) => { ui.openPanels[id] = e.currentTarget.open; }}>
  <summary class="flex items-center gap-2 px-3 py-2.5 font-semibold">
    {title}
    <Chip tone={source !== "stored" ? "ok" : ""}>{source}</Chip>
    {#if empty}<Chip tone="warn">empty</Chip>{/if}
  </summary>
  <div class="overflow-x-auto px-3 pb-3">
    {#if empty}
      <div class="empty">none</div>
    {:else}
      {@render children?.(value)}
      {#if json}<JsonBlock value={value} />{/if}
    {/if}
  </div>
</details>
