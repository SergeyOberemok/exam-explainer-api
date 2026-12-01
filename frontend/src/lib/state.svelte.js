// Shared state of the page (Svelte 5 runes). One object, so components read `ui.x` and the
// functions below are the only writers.
import * as api from "./api.js";
import { IS_ID } from "./api.js";

export const ui = $state({
  apiKey: api.loadKey(),
  theme: "light",
  options: { stages: [], dry_stages: [], models: [], default_model: "" },
  error: "",            // the find box's error line
  finding: false,
  hits: null,           // null, or { items, total } of a text search
  held: { items: [], total: 0, state: "", source: "" },
  question: null,       // id of the loaded question
  current: null,        // { original, stored }
  results: null,        // { data, source }: what the right column draws
  steps: [],            // events of the run in progress / last run
  planned: [],
  // run form
  selected: {},         // stage -> checked
  persist: false,
  force: false,
  model: "",
  run: { active: false, state: "" },
  openPanels: {},       // panel key -> open (kept across runs)
});

let loadToken = 0;      // the latest load; a response to an older one is dropped
let controller = null;  // the AbortController of the run in progress

// --- theme ---------------------------------------------------------------------------------
function applyTheme(theme) {
  ui.theme = theme;
  document.documentElement.dataset.theme = theme;
}
export function toggleTheme() {
  const next = ui.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem("evaluate.theme", next); } catch { /* not kept */ }
}

// --- options and the run form ----------------------------------------------------------------
export async function loadOptions() {
  try {
    ui.options = await api.getOptions();
    ui.error = "";
    ui.model ||= ui.options.default_model;
    syncStages();
  } catch (err) {
    ui.error = `options: ${err.message}`;
  }
}

// A dry run keeps to the steps that have a dry form; a saving run can choose any.
export function stageEnabled(stage) {
  return ui.persist || ui.options.dry_stages.includes(stage);
}
export function syncStages() {
  for (const s of ui.options.stages) {
    if (!(s in ui.selected)) ui.selected[s] = ui.options.dry_stages.includes(s);
    if (!stageEnabled(s)) ui.selected[s] = false;
  }
}
export function setPersist(on) {
  ui.persist = on;
  if (!on) ui.force = false;
  syncStages();
}
// Ticks exactly the steps the question still needs and switches to a saving run.
export function selectMissing(missing) {
  setPersist(true);
  for (const s of ui.options.stages) ui.selected[s] = missing.includes(s);
}

export function setKey(value) {
  ui.apiKey = value;
  api.setKey(value);
  if (!ui.options.stages.length) loadOptions(); // they failed without the key
  loadHeld();
}

// --- finding a question ----------------------------------------------------------------------
export async function find(text) {
  text = text.trim();
  ui.error = "";
  if (IS_ID.test(text)) return loadQuestion(text);
  if (text.length < 2) { ui.error = "Type a question id or at least 2 characters of its text."; return; }
  ui.finding = true;
  try {
    const res = await api.searchQuestions(text);
    ui.hits = res;
    if (res.items.length === 1) return await loadQuestion(res.items[0].id);
  } catch (err) {
    ui.error = `search: ${err.message}`;
  } finally { ui.finding = false; }
}

export async function loadQuestion(id) {
  const mine = ++loadToken;
  ui.error = "";
  ui.finding = true;
  try {
    const view = await api.getQuestion(id);
    if (mine !== loadToken) return;
    controller?.abort(); // a run of the previous question must not draw over this one
    ui.current = view;
    ui.question = id;
    history.replaceState(null, "", `#${id}`);
    ui.hits = null; // found: the search box and its hits are done with
    ui.steps = [];
    ui.planned = [];
    ui.run.state = "";
    ui.results = { data: view.stored, source: "stored" };
    return true;
  } catch (err) {
    if (mine === loadToken) ui.error = err.message;
  } finally { if (mine === loadToken) ui.finding = false; }
}

// Reads the question's view again after a saving run or a release: only the left side is
// redrawn, so the run's results stay on the right.
export async function refreshOriginal() {
  const id = ui.question;
  if (!id) return;
  try {
    const view = await api.getQuestion(id);
    if (id === ui.question) ui.current.original = view.original;
  } catch { /* the old view stays */ }
}

// --- questions held for manual processing -----------------------------------------------------
export async function loadHeld() {
  try {
    const { items, total } = await api.getHeld(ui.held.source.trim());
    ui.held.items = items;
    ui.held.total = total;
    ui.held.state = total ? `${items.length} of ${total} held` : "none held";
  } catch (err) {
    ui.held.state = err.message;
  }
}

export async function setHold(held) {
  if (!ui.question) return;
  try {
    await api.setHold(ui.question, held);
  } catch (err) { ui.error = err.message; return; }
  await refreshOriginal();
  await loadHeld();
}

// --- the run ---------------------------------------------------------------------------------
export function stopRun() { controller?.abort(); }

export async function runPipeline() {
  const stages = ui.options.stages.filter((s) => ui.selected[s]);
  const persist = ui.persist;
  const id = ui.question;
  if (!id || !stages.length) return;
  if (persist && !confirm(`Run ${stages.join(", ")} and WRITE the results for this question?`)) return;

  const source = persist ? "saved" : "dry run";
  const mine = (controller = new AbortController());
  const started = Date.now();
  const elapsed = () => Math.round((Date.now() - started) / 1000);
  ui.run.active = true;
  ui.steps = [];
  ui.planned = stages;
  ui.results = { data: ui.current.stored, source: "stored" };
  const tick = setInterval(() => { ui.run.state = `running… ${elapsed()}s`; }, 500);
  try {
    let finished = false;
    for await (const event of api.runStream(id, { stages, model: ui.model, persist, force: persist && ui.force }, mine.signal)) {
      if (id !== ui.question) return;
      if (event.stage === "done") finished = true; else ui.steps.push(event);
      ui.results = { data: event.result, source };
      if (persist) ui.current.stored = event.result; // what is stored now
    }
    const failed = ui.steps.filter((s) => s.status.startsWith("failed")).length;
    ui.run.state = (finished ? "done" : "stream ended early") + ` in ${elapsed()}s` + (failed ? `, ${failed} failed` : "");
  } catch (err) {
    if (mine.signal.aborted) {
      if (id === ui.question) ui.run.state = `stopped after ${elapsed()}s`;
    } else ui.run.state = `stream broke: ${err.message || err}`;
  } finally {
    clearInterval(tick);
    // A saving run (also a stopped or broken one) may have written steps or released the question.
    if (persist && id === ui.question) { await refreshOriginal(); await loadHeld(); }
    if (controller === mine) { controller = null; ui.run.active = false; }
  }
}

// --- start -------------------------------------------------------------------------------------
export async function init() {
  let theme = null;
  try { theme = localStorage.getItem("evaluate.theme"); } catch { /* none */ }
  applyTheme(theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  await loadOptions();
  loadHeld();
  if (IS_ID.test(location.hash.slice(1))) loadQuestion(location.hash.slice(1));
}
