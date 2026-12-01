<script>
  import Chip from "./Chip.svelte";
  import JsonBlock from "./JsonBlock.svelte";
  import { LETTER } from "./api.js";
  import { ui, selectMissing, setHold } from "./state.svelte.js";

  let o = $derived(ui.current?.original);
  let story = $derived(o?.story || {});
  let missing = $derived(o?.missing || []);
</script>

<div class="card">
  <h2 class="card-title">Original question</h2>
  {#if !o}
    <div class="empty">Find a question by id or by its text.</div>
  {:else}
    <div class="row">
      <Chip>{o.section || "no section"}</Chip>
      {#if o.assessment_type}<Chip>{o.assessment_type}</Chip>{/if}
      {#if o.chapter}<Chip>chapter: {o.chapter}</Chip>{:else}<Chip tone="warn">no chapter</Chip>{/if}
      {#if story.stage}<Chip>stage: {story.stage}</Chip>{/if}
    </div>

    <div class="row my-1.5">
      {#if o.held}<Chip tone="warn">held: not in the game</Chip>{:else}<Chip tone="ok">in the game</Chip>{/if}
      {#if missing.length}
        <span class="muted">needs:</span>
        {#each missing as m}<Chip>{m}</Chip>{/each}
        <button type="button" class="btn-ghost" onclick={() => selectMissing(missing)}>Select missing steps</button>
      {:else}
        <Chip tone="ok">nothing missing</Chip>
      {/if}
      {#if o.held}
        <button type="button" class="btn-ghost"
          onclick={() => { if (confirm("Release this question into the game as it is?")) setHold(false); }}>Release to game</button>
      {:else}
        <button type="button" class="btn-ghost" onclick={() => setHold(true)}>Hold</button>
      {/if}
    </div>

    {#if o.scenario}
      <details><summary class="muted">Scenario paragraph</summary><p class="my-2">{o.scenario}</p></details>
    {/if}
    <p class="my-2 font-semibold">{o.stem || o.question}</p>

    <ol class="my-1.5 space-y-1">
      {#each o.answers as a, i}
        <li class="rounded-md border px-2 py-1.5" class:border-ok={a.correct} class:border-line={!a.correct}>
          <span class="mr-1.5 font-bold">{LETTER(i)}</span>{a.text}
          {#if a.correct}<Chip tone="ok">correct</Chip>{/if}
          {#if a.feedback}<div class="mt-0.5 text-xs text-muted">{a.feedback}</div>{/if}
        </li>
      {/each}
    </ol>

    <h3>Explanation</h3>
    <p>{o.explanation || "—"}</p>

    {#if story.beat}
      <div class="kv"><span>beat</span><span>{story.beat}</span><span>win</span><span>{story.win || ""}</span><span>fail</span><span>{story.fail || ""}</span></div>
    {/if}
    {#if o.objectives}
      <div class="row mt-1.5">
        objectives:
        {#each o.objectives.objectives || [] as k}<Chip>{k}</Chip>{/each}
        <Chip>level {o.objectives.level}</Chip><Chip>difficulty {o.objectives.difficulty}</Chip>
      </div>
    {/if}
    <JsonBlock label="original JSON" value={o} />
  {/if}
</div>
