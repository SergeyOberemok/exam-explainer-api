<script>
  import { ui, stageEnabled, setPersist, runPipeline, stopRun } from "./state.svelte.js";

  let ready = $derived(!!ui.question && !ui.run.active && ui.options.stages.some((s) => ui.selected[s]));
</script>

<div class="card">
  <h2 class="card-title">Run pipeline</h2>
  <div class="flex flex-wrap gap-x-3 gap-y-1">
    {#each ui.options.stages as s (s)}
      <label class="inline-flex items-center gap-1" title={ui.options.dry_stages.includes(s) ? "" : "no dry form: only a saving run does it"}>
        <input type="checkbox" bind:checked={ui.selected[s]} disabled={!stageEnabled(s) || ui.run.active} />{s}
      </label>
    {/each}
  </div>
  <div class="row mt-2">
    <label for="model" class="sr-only">Model</label>
    <select id="model" class="field" bind:value={ui.model}>
      {#each ui.options.models as m}<option value={m}>{m}</option>{/each}
    </select>
    <button type="button" class="btn" disabled={!ready} onclick={runPipeline}>
      {ui.persist ? "Run and save" : "Run pipeline"}
    </button>
    {#if ui.run.active}<button type="button" class="btn-ghost" onclick={stopRun}>Stop</button>{/if}
    <label class="muted" title="A real run: the steps write their records to the database, as the import and the backfill do">
      <input type="checkbox" checked={ui.persist} disabled={ui.run.active} onchange={(e) => setPersist(e.currentTarget.checked)} /> save to database
    </label>
    {#if ui.persist}
      <label class="muted" title="Redo steps whose result is current"><input type="checkbox" bind:checked={ui.force} /> force</label>
    {/if}
    <span class="muted" aria-live="polite">{ui.run.state}</span>
  </div>
</div>
