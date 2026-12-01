<script>
  import { ui, find, loadQuestion } from "./state.svelte.js";

  let text = $state("");

  async function submit(e) {
    e.preventDefault();
    const loaded = await find(text);
    if (loaded) text = "";
  }
  // Enter finds, Shift+Enter makes a new line.
  function keydown(e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); e.currentTarget.form.requestSubmit(); }
  }
  const plain = (q) => q.replace(/^SCENARIO:.*?QUESTION:\s*/s, "");
  const clip = (s, n) => (s.length > n ? s.slice(0, n) + "…" : s);
</script>

<div class="card">
  <h2 class="card-title">Find question</h2>
  <form class="flex gap-2" onsubmit={submit}>
    <label for="qid" class="sr-only">Question id or text</label>
    <textarea id="qid" rows="2" class="field min-w-0 flex-1 resize-y" autocomplete="off"
      placeholder="question id (24 hex chars) or question text to search"
      bind:value={text} onkeydown={keydown}></textarea>
    <button type="submit" class="btn self-start" disabled={ui.finding}>Find</button>
  </form>
  {#if ui.error}<div class="error mt-1" role="alert">{ui.error}</div>{/if}

  {#if ui.hits}
    {#if !ui.hits.items.length}
      <div class="empty mt-2">No question matches.</div>
    {:else}
      <div class="mt-2 text-xs text-muted">{ui.hits.items.length} of {ui.hits.total} matches — click one to load it</div>
      <ul class="max-h-[360px] overflow-y-auto">
        {#each ui.hits.items as hit (hit.id)}
          <li>
            <button type="button" class="pick block w-full text-left" title={hit.question} onclick={() => loadQuestion(hit.id)}>
              <div class="text-xs text-muted">{hit.section || "no section"} · score {hit.score.toFixed(2)} · {hit.id}</div>
              {clip(plain(hit.question), 220)}
            </button>
          </li>
        {/each}
      </ul>
    {/if}
  {/if}
</div>
