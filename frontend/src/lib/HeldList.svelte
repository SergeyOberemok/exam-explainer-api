<script>
  import { ui, loadHeld, loadQuestion } from "./state.svelte.js";
</script>

<div class="card">
  <h2 class="card-title">Waiting for the pipeline</h2>
  <div class="row">
    <label for="held-source" class="sr-only">Source file</label>
    <input id="held-source" type="text" class="field" size="22" placeholder="source file (any)"
      bind:value={ui.held.source} onchange={loadHeld} />
    <button type="button" class="btn-ghost" onclick={loadHeld}>Refresh</button>
    <span class="muted">{ui.held.state}</span>
  </div>
  <ul class="mt-2 max-h-[360px] overflow-y-auto">
    {#each ui.held.items as q (q.id)}
      <li>
        <button type="button" class={["pick block w-full text-left", { "pick-current": q.id === ui.question }]}
          title={q.question} onclick={() => loadQuestion(q.id)}>
          <div class="text-xs text-muted">{q.section || "no section"} · {q.source} · {q.id}</div>
          {q.question}
          <div class="text-xs text-muted">{q.missing.length ? `needs: ${q.missing.join(", ")}` : "nothing missing"}</div>
        </button>
      </li>
    {/each}
  </ul>
</div>
