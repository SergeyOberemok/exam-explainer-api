<script>
  import Chip from "./Chip.svelte";
  import Panel from "./Panel.svelte";
  import Table from "./Table.svelte";
  import Diagram from "./Diagram.svelte";
  import JsonBlock from "./JsonBlock.svelte";
  import { LETTER } from "./api.js";
  import { ui } from "./state.svelte.js";

  let r = $derived(ui.results?.data ?? {});
  let source = $derived(ui.results?.source ?? "stored");
  let m = $derived(r.mermaid || {});
  let beat = $derived((r.beat ?? ui.current?.original?.story?.beat) || null);
  let stepsValue = $derived(ui.steps.length || ui.planned.length ? ui.steps : null);

  const IMPACT = { success: "ok", partial: "warn", failure: "bad" };
  const BEAT = { action: "", effect: "warn", signal: "ok" };
  // "ok" is a dry step, "ok or current" a saving one.
  const statusTone = (s) => (s.startsWith("ok") ? "ok" : s.startsWith("failed") ? "bad" : "warn");
  const sourceTone = (s) => (s === "explicit" ? "ok" : s === "inferred" ? "warn" : "");
  const list = (a) => (a || []).join(", ");
  // The matching rule of `highlights.find_spans`: case-free, words with any whitespace
  // between them, whole words, longest first, no overlaps.
  const word = "[\\p{L}\\p{N}_]";
  function segments(text, phrases) {
    const taken = [];
    const ordered = [...new Set(phrases.map((p) => p.trim()).filter(Boolean))].sort(
      (x, y) => y.length - x.length || x.toLowerCase().localeCompare(y.toLowerCase()),
    );
    for (const phrase of ordered) {
      const body = phrase.split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s+");
      const re = new RegExp(`(?<!${word})${body}(?!${word})`, "giu");
      for (const m of (text || "").matchAll(re)) {
        const [s, e] = [m.index, m.index + m[0].length];
        if (!taken.some(([ts, te]) => s < te && ts < e)) taken.push([s, e]);
      }
    }
    taken.sort((x, y) => x[0] - y[0]);
    const out = [];
    let at = 0;
    for (const [s, e] of taken) {
      out.push({ text: text.slice(at, s) }, { text: text.slice(s, e), mark: true });
      at = e;
    }
    out.push({ text: (text || "").slice(at) });
    return out;
  }
  const entityHead = ["name", "kind", "ref", "icon", "aliases"];
</script>

{#snippet marked(text, phrases)}
  {#each segments(text, phrases) as seg}{#if seg.mark}<mark>{seg.text}</mark>{:else}{seg.text}{/if}{/each}
{/snippet}

{#snippet chipCell(c)}
  {#if c && typeof c === "object" && "chip" in c}<Chip tone={c.tone ?? ""}>{c.chip}</Chip>{:else}{c ?? ""}{/if}
{/snippet}

{#snippet facts(items)}
  <Table headers={["text", "source", "evidence"]} cell={chipCell}
    rows={(items || []).map((f) => [f.text, { chip: f.source_status, tone: sourceTone(f.source_status) }, f.evidence])} />
{/snippet}

{#snippet pairs(obj)}
  <div class="kv">{#each Object.entries(obj || {}) as [k, v]}<span>{k}</span><span>{v}</span>{/each}</div>
{/snippet}

<!-- One answer tried as a strategy: `OptionPlayout`, and the same fields of a `GameOutcome`. -->
{#snippet strategy(o, impact)}
  <h3>{LETTER(o.index)} {#if impact}<Chip tone={IMPACT[impact]}>{impact}</Chip>{/if}</h3>
  <Table headers={["beat", "text"]} cell={chipCell}
    rows={(o.beats || []).map((b) => [{ chip: b.kind, tone: BEAT[b.kind] }, b.text])} />
  <div class="kv mt-1"><span>finding</span><span>{o.finding || "—"}</span><span>next move</span><span>{o.next_move || "—"}</span></div>
{/snippet}

{#snippet flowTables(f)}
  <h3>Nodes ({f.nodes.length})</h3>
  <Table headers={["id", "type", "label", "entities", "flags"]} cell={chipCell}
    rows={f.nodes.map((n) => [n.id, { chip: n.type }, n.label, list(n.entity_ids),
      [n.is_question && "question", n.added && "added", n.condition_id].filter(Boolean).join(", ")])} />
  <h3>Edges ({f.edges.length})</h3>
  <Table headers={["source → target", "type", "label"]} rows={f.edges.map((e) => [`${e.source} → ${e.target}`, e.type, e.label])} />
{/snippet}

<section class="flex min-w-0 flex-col gap-3">
  <Panel id="steps" title="Steps" {source} value={stepsValue} json={false}>
    {#snippet children(steps)}
      <Table headers={["step", "status", "tokens", "tries", "s", "detail / warnings"]} cell={chipCell}
        rows={[
          ...steps.map((s) => [s.stage, { chip: s.status, tone: statusTone(s.status) }, s.tokens || "",
            s.attempts > 1 ? { chip: String(s.attempts), tone: "warn" } : s.attempts || "", s.seconds ?? "",
            [s.detail, ...(s.warnings || [])].filter(Boolean).join("\n")]),
          ...ui.planned.filter((p) => !steps.some((s) => s.stage === p))
            .map((p) => [p, { chip: steps.length ? "waiting" : "queued" }, "", "", "", ""]),
        ]} />
    {/snippet}
  </Panel>

  <Panel id="parts" title="Parts" {source} value={r.parts?.length ? r.parts : null}>
    {#snippet children(parts)}
      <Table headers={["role", "text", "entities"]} cell={chipCell}
        rows={parts.map((x) => [{ chip: x.role }, x.text, list(x.entity_ids)])} />
    {/snippet}
  </Panel>

  <!-- `Background`: how the components the question names work (key-free), shown in the briefing. -->
  <Panel id="background" title="Background (how the named components work)" {source} value={r.background}>
    {#snippet children(b)}
      {#if b.facts.length}
        <Table headers={["fact", "entities"]} cell={chipCell} rows={b.facts.map((x) => [x.text, list(x.entity_ids)])} />
      {:else}
        <p>No facts: the question turns on what it states.</p>
      {/if}
    {/snippet}
  </Panel>

  <!-- `Analogy`: an everyday picture of the problem (key-free, in the briefing) and its
       payoff (written with the key, shown only after answering). -->
  <Panel id="analogy" title="Analogy (setup before, payoff after answering)" {source} value={r.analogy}>
    {#snippet children(a)}
      <p>{a.setup}</p>
      <Table headers={["everyday element", "stands for"]} cell={chipCell}
        rows={a.mapping.map((x) => [x.element, { chip: x.entity_id }])} />
      <h3>Payoff (after answering)</h3>
      <p>{r.analogy_payoff || "Not written yet: run the analogy_payoff step."}</p>
    {/snippet}
  </Panel>

  <Panel id="entities" title="Actors / entities" {source} value={r.entities}>
    {#snippet children(e)}
      <h3>Question</h3>
      <Table headers={entityHead} cell={chipCell} rows={(e.question || []).map((x) => [x.name, { chip: x.kind }, x.ref, x.icon ?? "", list(x.aliases)])} />
      {#each e.answers || [] as a, i}
        <h3>Answer {LETTER(i)}</h3>
        <Table headers={entityHead} cell={chipCell} rows={(a.entities || []).map((x) => [x.name, { chip: x.kind }, x.ref, x.icon ?? "", list(x.aliases)])} />
      {/each}
    {/snippet}
  </Panel>

  <Panel id="icons" title="Icons (as the card draws them: entity catalog)" {source} value={r.entities}>
    {#snippet children(e)}
      <div class="kv">
        <span>question</span><span>{e.question_icon ?? "—"}</span>
        {#each e.answers || [] as a, i}<span>answer {LETTER(i)}</span><span>{a.icon ?? "—"}</span>{/each}
        {#each e.question || [] as x}<span>· {x.name}</span><span>{x.icon ?? "—"}</span>{/each}
      </div>
    {/snippet}
  </Panel>

  <Panel id="picked_icons" title="Stored icon picks (the removed icon step; a fallback)" {source} value={r.icons}>
    {#snippet children(i)}
      <h3>Entities</h3>{@render pairs(i.entities)}
      <h3>Actions</h3>
      {#if Object.keys(i.actions || {}).length}{@render pairs(i.actions)}{:else}<p class="muted">none</p>{/if}
    {/snippet}
  </Panel>

  <Panel id="decomposition" title="Decomposition" {source} value={r.decomposition}>
    {#snippet children(d)}
      {const g = $derived(d.goals_and_requirements || {})}
      <p>{d.question_summary}</p>
      <details open><summary><strong>Intent</strong></summary>
        <div class="kv">
          <span>primary</span><span>{d.question_intent.primary}</span>
          <span>secondary</span><span>{list(d.question_intent.secondary) || "—"}</span>
          <span>task</span><span>{d.question_intent.question_task}</span>
          <span>target</span><span>{d.question_intent.target_of_question}</span>
          <span>success</span><span>{(d.question_intent.success_criteria || []).join("; ") || "—"}</span>
        </div></details>
      <details open><summary><strong>Context</strong></summary>
        <p>{d.context.description}</p>
        <h3>Current state</h3>{@render facts(d.context.current_state)}
        <h3>Desired state</h3>{@render facts(d.context.desired_state)}</details>
      <details open><summary><strong>Entities ({d.entities.length})</strong></summary>
        <Table headers={["id", "name", "type", "source", "description / evidence"]} cell={chipCell}
          rows={d.entities.map((x) => [x.id, x.name, { chip: x.type }, { chip: x.source_status, tone: sourceTone(x.source_status) },
            x.description + (x.evidence ? ` “${x.evidence}”` : "")])} /></details>
      <details open><summary><strong>Events ({d.events.length})</strong></summary>
        <Table headers={["id", "name", "actor → target", "seq", "source"]} cell={chipCell}
          rows={d.events.map((x) => [x.id, x.name, `${x.actor_id ?? "—"} → ${x.target_id ?? "—"}`, x.sequence ?? "",
            { chip: x.source_status, tone: sourceTone(x.source_status) }])} /></details>
      <details open><summary><strong>Relationships ({d.relationships.length})</strong></summary>
        <Table headers={["source", "type", "target", "status"]} cell={chipCell}
          rows={d.relationships.map((x) => [x.source_id, x.type, x.target_id, { chip: x.source_status, tone: sourceTone(x.source_status) }])} /></details>
      <details open><summary><strong>Problem</strong></summary>
        <h3>Symptoms</h3>{@render facts(d.problem.symptoms)}
        <h3>Root causes</h3>{@render facts(d.problem.root_causes)}
        <h3>Consequences</h3>{@render facts(d.problem.consequences)}
        <div class="muted">affected: {list(d.problem.affected_entities) || "—"}</div></details>
      <details open><summary><strong>Conditions ({d.conditions.length})</strong></summary>
        <Table headers={["id", "description", "type", "evaluation", "source"]} cell={chipCell}
          rows={d.conditions.map((x) => [x.id, x.description, x.condition_type, x.evaluation, { chip: x.source_status, tone: sourceTone(x.source_status) }])} /></details>
      <details open><summary><strong>Goals &amp; requirements</strong></summary>
        {#each Object.entries(g) as [k, v]}<h3>{k.replaceAll("_", " ")}</h3>{@render facts(v)}{/each}</details>
      <details open><summary><strong>Answer options</strong></summary>
        <Table headers={["", "mechanism", "entities"]} rows={d.answer_options.map((o) => [LETTER(o.index), o.mechanism, list(o.entity_ids)])} /></details>
      <details open><summary><strong>Ambiguities &amp; unknowns</strong></summary>
        {#if d.ambiguities_and_unknowns.length}<ul class="list-disc pl-5">{#each d.ambiguities_and_unknowns as a}<li>{a}</li>{/each}</ul>{:else}<div class="empty">none</div>{/if}</details>
    {/snippet}
  </Panel>

  <Panel id="beat" title="Beat (before the question)" source={r.beat == null ? "stored" : source} value={beat} json={false}>
    {#snippet children(b)}<p>{b}</p>{/snippet}
  </Panel>

  <Panel id="flow" title="Flow (before answering)" {source} value={r.flow}>
    {#snippet children(f)}
      {const v = $derived(f.visualization)}
      <div class="kv">
        <span>view</span><span>{v.primary}{v.secondary.length ? ` (+${v.secondary.join(", ")})` : ""}</span>
        <span>reason</span><span>{v.reason}</span><span>trigger</span><span>{f.trigger ?? ""}</span>
      </div>
      <div class="my-2"><Diagram source={m.flow} /></div>
      {@render flowTables(f)}
    {/snippet}
  </Panel>

  <!-- `OptionFlows`: key-free and unjudged, shown on the answer cards before answering. -->
  <Panel id="option_flows" title="Answer steps (before answering)" {source} value={r.option_flows}>
    {#snippet children(x)}
      {#each x.options as o, i}
        <h3>{LETTER(o.index)} <span class="font-normal">{o.trigger}</span> <Chip>{o.nodes.length} nodes</Chip></h3>
        <div class="my-2"><Diagram source={m.options?.[i]} /></div>
      {/each}
    {/snippet}
  </Panel>

  <Panel id="resolution" title="Resolution" {source} value={r.resolution}>
    {#snippet children(x)}
      <p><strong>Rule: </strong>{x.rule}</p>
      <h3>Answer requirements</h3>
      <ul class="list-disc pl-5">{#each x.answer_requirements as q}<li>{q}</li>{/each}</ul>
      <h3>Options</h3>
      <Table headers={["", "verdict", "impact", "consequence", "supports", "gaps", "reason"]} cell={chipCell}
        rows={x.options.map((o) => [LETTER(o.index), { chip: o.verdict, tone: o.verdict === "correct" ? "ok" : "bad" },
          { chip: o.impact, tone: IMPACT[o.impact] }, o.consequence || "—", (o.supported_requirements || []).join("; "),
          (o.gaps || []).join("; "), o.reason])} />
      <h3>Resolved flow</h3>
      <Diagram source={m.resolution} />
    {/snippet}
  </Panel>

  <Panel id="playout" title="Strategies (each answer played out)" {source} value={r.playout}>
    {#snippet children(p)}
      {#each p.options as o}
        {@render strategy(o, r.resolution?.options.find((x) => x.index === o.index)?.impact)}
      {/each}
    {/snippet}
  </Panel>

  <!-- `Keywords`: the phrases the game and the vault highlight after answering
       (`highlights.py`), found by the same rule as `highlights.find_spans`. -->
  <Panel id="highlights" title="Keywords (highlighted after answering)" {source} value={r.highlights?.length ? r.highlights : null}>
    {#snippet children(phrases)}
      <p>{#each phrases as p}<Chip>{p}</Chip> {/each}</p>
      {#if r.contrast?.length}
        <h3>What the problem hubs say sets it apart</h3>
        <ul>{#each r.contrast as line}<li>{line}</li>{/each}</ul>
      {/if}
      {const o = $derived(ui.current?.original)}
      {#if o}
        <h3>Marked</h3>
        <p>{@render marked(o.stem || o.question, phrases)}</p>
        {#each o.answers as a}
          <p>{LETTER[a.index]}{a.correct ? " ✓" : ""}. {@render marked(a.text, phrases)}</p>
        {/each}
        <p>{@render marked(o.explanation, phrases)}</p>
      {/if}
    {/snippet}
  </Panel>

  {#if r.game || !r.game_missing?.length}
    <Panel id="game" title="Game card (compose, /v2/game)" {source} value={r.game}>
      {#snippet children(g)}
        {const card = $derived(g.public)}
        {const key = $derived(g.key)}
        {const names = $derived(Object.fromEntries(card.cast.map((c) => [c.ref, c])))}
        {const member = (ref) => (names[ref] ? `${names[ref].name} ‹${names[ref].icon}›` : ref)}
        {#if card.beat}<p class="muted">{card.beat}</p>{/if}
        <h3>1. Briefing</h3>
        <Table headers={["role", "text", "cast"]} cell={chipCell}
          rows={[...card.briefing.map((x) => [{ chip: x.role }, x.text, x.entity_ids.map(member).join(", ")]),
            [{ chip: "ask", tone: "ok" }, card.ask.text, card.ask.entity_ids.map(member).join(", ")]]} />
        {#if card.requirements?.length}
          <h3>Requirements</h3>
          <ul class="list-disc pl-5">{#each card.requirements as q}<li>{q}</li>{/each}</ul>
        {/if}
        <h3>2. Tools</h3>
        <Table headers={["", "icon", "label", "made of", "text"]}
          rows={card.tools.map((t) => [LETTER(t.index), t.icon || "—", t.label, t.components.map(member).join(", "), t.text])} />
        <h3>Cast ({card.cast.length})</h3>
        <Table headers={["ref", "name", "type", "icon", "in the scene"]} cell={chipCell}
          rows={card.cast.map((c) => [c.ref, c.name, { chip: c.type }, c.icon, c.scene ? "yes" : "answer only"])} />
        <h3>Actions ({(card.actions || []).length})</h3>
        {#if (card.actions || []).length}
          <Table headers={["#", "icon", "action", "by", "on", "reads", "makes"]}
            rows={card.actions.map((a) => [a.sequence, a.icon, a.name, a.actor ? member(a.actor) : "—", a.target ? member(a.target) : "—",
              a.inputs.map(member).join(", ") || "—", a.outputs.map(member).join(", ") || "—"])} />
        {:else}<p class="muted">no actions</p>{/if}
        <h3>3. Map</h3>
        {#if card.map?.nodes?.length}{@render flowTables(card.map)}{:else}<p class="muted">no map</p>{/if}
        <h3>4. Outcomes (after answering)</h3>
        <Table headers={["", "impact", "consequence", "misconception"]} cell={chipCell}
          rows={key.outcomes.map((o) => [LETTER(o.index) + (o.index === key.correct ? " ✓" : ""), { chip: o.impact, tone: IMPACT[o.impact] },
            o.consequence, o.misconception || "—"])} />
        <div class="kv mt-2"><span>win</span><span>{key.win || "—"}</span><span>fail</span><span>{key.fail || "—"}</span><span>rule</span><span>{key.rule || "—"}</span></div>
        {#if key.outcomes.some((o) => o.beats?.length)}
          <details><summary><strong>Strategies in the key</strong></summary>
            {#each key.outcomes as o}{@render strategy(o, o.impact)}{/each}
          </details>
        {/if}
      {/snippet}
    </Panel>
  {:else}
    <Panel id="game" title="Game card (compose, /v2/game): not composed" {source} value={r.game_missing} json={false}>
      {#snippet children(missing)}
        <ul>{#each missing as x}<li class="error">missing {x}</li>{/each}</ul>
      {/snippet}
    </Panel>
  {/if}

  <details class="rounded-lg border border-line bg-panel">
    <summary class="px-3 py-2.5 font-semibold">Raw result</summary>
    <div class="px-3 pb-3"><JsonBlock label="everything" value={r} /></div>
  </details>
</section>
