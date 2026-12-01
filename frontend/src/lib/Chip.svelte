<script>
  // tone: "" | "ok" | "bad" | "warn"
  let { tone = "", children } = $props();
</script>

<span class="chip" class:chip-ok={tone === "ok"} class:chip-bad={tone === "bad"} class:chip-warn={tone === "warn"}>{@render children?.()}</span>
