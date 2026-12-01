<script>
  import Header from "./lib/Header.svelte";
  import FindQuestion from "./lib/FindQuestion.svelte";
  import HeldList from "./lib/HeldList.svelte";
  import OriginalQuestion from "./lib/OriginalQuestion.svelte";
  import RunPanel from "./lib/RunPanel.svelte";
  import Results from "./lib/Results.svelte";
  import { ui } from "./lib/state.svelte.js";
</script>

<Header />
<main class="grid gap-4 p-4 lg:grid-cols-[minmax(320px,2fr)_3fr]">
  <section class="flex min-w-0 flex-col gap-3">
    <FindQuestion />
    <HeldList />
    <OriginalQuestion />
    <RunPanel />
  </section>
  {#if ui.results}
    <Results />
  {:else}
    <div class="card empty">Results appear here: first what is stored, then the run as each step finishes.</div>
  {/if}
</main>
