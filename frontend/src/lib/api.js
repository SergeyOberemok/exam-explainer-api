// Calls to the API. The key is kept for this browser only.
const API = "/evaluate";
const KEY = "evaluate.apikey";

export const IS_ID = /^[0-9a-fA-F]{24}$/;
export const LETTER = (i) => String.fromCharCode(65 + i);

export function loadKey() {
  try { return localStorage.getItem(KEY) || ""; } catch { return ""; }
}
export function saveKey(value) {
  try { localStorage.setItem(KEY, value); } catch { /* private window: the key just isn't kept */ }
}

let currentKey = loadKey();
export function setKey(value) { currentKey = value; saveKey(value); }

function headers(json = false) {
  const out = {};
  if (currentKey) out["X-API-Key"] = currentKey;
  if (json) out["Content-Type"] = "application/json";
  return out;
}

export async function failure(res) {
  try {
    const body = await res.json();
    return `${res.status}: ${typeof body.detail === "string" ? body.detail : JSON.stringify(body)}`;
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

async function json(res) {
  if (!res.ok) throw new Error(await failure(res));
  return res.json();
}

export const getOptions = () => fetch(`${API}/options`, { headers: headers() }).then(json);

export function getHeld(source) {
  const params = new URLSearchParams({ limit: "100" });
  if (source) params.set("source", source);
  return fetch(`${API}/questions?${params}`, { headers: headers() }).then(json);
}

export const getQuestion = (id) => fetch(`${API}/questions/${id}`, { headers: headers() }).then(json);

export const setHold = (id, held) =>
  fetch(`${API}/questions/${id}/${held ? "hold" : "release"}`, { method: "POST", headers: headers() }).then(json);

// `POST /v1/search/questions`: a $text query; the body form takes a whole pasted question.
export const searchQuestions = (q) =>
  fetch("/v1/search/questions", {
    method: "POST", headers: headers(true), body: JSON.stringify({ q: q.slice(0, 2000), limit: 20 }),
  }).then(json);

// The run streams JSON Lines: one event per finished step, then {"stage": "done"}.
export async function* runStream(id, body, signal) {
  const res = await fetch(`${API}/questions/${id}/run`, {
    method: "POST", headers: headers(true), body: JSON.stringify(body), signal,
  });
  if (!res.ok) throw new Error(await failure(res));
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (line) yield JSON.parse(line);
    }
  }
}
