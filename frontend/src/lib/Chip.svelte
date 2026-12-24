<script>
  // tone: "" | "ok" | "bad" | "warn"
  let { tone = "", children } = $props();
</script>

<span class={["chip", tone && `chip-${tone}`]}>{@render children?.()}</span>
