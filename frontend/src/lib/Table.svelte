<script>
  // headers: string[]; rows: any[][]; a cell is text, or the snippet `cell(value)` when given.
  let { headers, rows, cell } = $props();
</script>

{#if !rows.length}
  <div class="empty">none</div>
{:else}
  <table class="tbl">
    <thead><tr>{#each headers as t}<th>{t}</th>{/each}</tr></thead>
    <tbody>
      {#each rows as r}
        <tr>{#each r as c}<td>{#if cell}{@render cell(c)}{:else}{c ?? ""}{/if}</td>{/each}</tr>
      {/each}
    </tbody>
  </table>
{/if}
