// Mermaid is loaded on first use (its own chunk), so the page opens fast and still works
// when a diagram fails. Each source is drawn once per theme and reused; mermaid.render is not
// safe to run concurrently, so draws go one at a time.
let lib = null;
let configuredTheme = null;
let queue = Promise.resolve();
const drawn = new Map(); // `${theme}|${source}` -> Promise<svg>

async function load(theme) {
  lib ??= import("mermaid").then((m) => m.default);
  let m;
  try { m = await lib; } catch (err) { lib = null; throw err; } // retried on the next diagram
  if (configuredTheme !== theme) {
    m.initialize({ startOnLoad: false, theme: theme === "dark" ? "dark" : "default", securityLevel: "strict" });
    configuredTheme = theme;
  }
  return m;
}

export function draw(source, theme) {
  const key = `${theme}|${source}`;
  if (!drawn.has(key)) {
    const id = `m${Math.random().toString(36).slice(2)}`;
    const svg = queue.then(() => load(theme)).then((m) => m.render(id, source)).then((r) => r.svg);
    queue = svg.catch(() => {});
    drawn.set(key, svg);
    svg.catch(() => drawn.delete(key)); // drawn again next time
  }
  return drawn.get(key);
}
