<script>
  import { ui, setKey, toggleTheme } from "./state.svelte.js";
</script>

<header class="flex flex-wrap items-center gap-3 border-b border-line px-4 py-3">
  <h1 class="text-base font-semibold">Prompt evaluation</h1>
  <span class="text-xs text-muted">
    {ui.persist
      ? "Saving run: the chosen steps WRITE their records to the database."
      : "Dry run: steps are computed in memory, nothing is written."}
  </span>
  <div class="ml-auto flex items-center gap-2">
    <button type="button" class="btn-ghost" onclick={toggleTheme} aria-label="Toggle dark mode">
      {ui.theme === "dark" ? "Light" : "Dark"}
    </button>
    <label for="apikey" class="muted">X-API-Key</label>
    <input id="apikey" type="password" class="field" size="18" placeholder="only if API_KEY is set"
      value={ui.apiKey} onchange={(e) => setKey(e.currentTarget.value)} />
  </div>
</header>
