"""Tag question notes with the question-shape patterns (`pattern/*`) a model finds in them.

Usage: uv run python scripts/classify_patterns.py [vault] [--only ID[,ID...]] [--all]
           [--dry-run] [--concurrency N] [--model M]
(vault defaults to VAULT_PATH, else ../claude-exam-questions)

Each question in `raw/` (`export_raw.py`, key included) is sent to the model (ICA, the
`ICA_*` settings) with the definitions below; its labels go to the ledger
`Wiki/pattern_labels.json` (`{id: {hash, labels: [{label, options, why}], applied,
rejected}}`), then the note's `pattern/*` tags are brought in line with it (`reconcile`).
Push with `push_findings.py`, then `export_raw.py`, as for any tag. The game shows these
tags on the card before an answer (a shape, not the fix; title, icon and summary from
`claude_exam.api.pattern_catalog`, whose keys must match `TAGS`); `options` and `why`
stay in the ledger.

Which questions are sent: those not in the ledger or whose message changed since (`hash`
over everything the model is sent: the type, question, options with their feedback, key
and explanation, and the definitions), so after an ingest only the new ones; `--only`
sends the given ids, `--all` every question. A question the model cannot answer, or whose
reply is malformed after MAX_TRIES, is reported and left out of the ledger, so the next
run tries it again.

Labels (neutral names: tags reach the game before answering, so none names the fix):
version-trap, near-twin, one-clause (multi-select only), evident, read-the-trace, partial,
real-name-misused. A near-twin is kept only when the wrong option's text is at least
NEAR_TWIN_MIN similar to a correct option's, so the tag means shared wording.

The note's tags: `applied` lists the `pattern/*` tags this script put (or found) on the
note for the current labels. A tag the labels hold that is missing from the note is added,
unless it is `rejected`; a tag in `applied` that the user since removed from the note
becomes `rejected` and is never added again (put it back by hand to undo that, or edit
the ledger); a tag in `applied` that a relabel no longer holds is removed. Tags the script
did not apply (hand tags, other tags) are never removed. --dry-run calls no model and
writes nothing; it lists the questions that would be sent and the tag changes the current
ledger would make.
"""

import asyncio
import difflib
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
from qlib import existing_ids, parse_flags, raw_paths, resolve_vault  # noqa: E402

LEDGER_REL = os.path.join("Wiki", "pattern_labels.json")
DEFAULT_MODEL = "claude-sonnet-5-5"
NEAR_TWIN_MIN = 0.6
MAX_TRIES = 3
TAGS = (
    "version-trap",
    "near-twin",
    "one-clause",
    "evident",
    "read-the-trace",
    "partial",
    "real-name-misused",
)

SYSTEM = """You label one certification-exam question (Claude API, Claude Code, Agent SDK, \
prompt and eval practice) with question-shape patterns. You see the answer key. Apply a \
label only when its definition clearly holds; most questions get zero to two labels. Be strict.

LABELS
- version-trap: a WRONG option is tempting because it was true on older Claude models or \
older API behaviour but is false for the model or platform the question names (e.g. sampling \
parameters such as temperature, manual budget_tokens, forcing a tool with tool_choice while \
thinking, assistant prefill, dated snapshot IDs, turning thinking off, effort levels, model IDs \
copied across platforms). The trap must be the model or version difference, not general ignorance.
- near-twin: a WRONG option and a CORRECT option share most of their wording and approach, and \
differ in one clause that decides (another target, scope, place, or order). Not merely the same topic.
- one-clause: ONLY for multi-select questions. A WRONG option reads as a sensible step and \
fails only because of one clause in it: a false reason ("because ..."), a wrong condition or \
scope, or a claimed effect it does not have. A reader who found one correct pick takes it as the \
second. Never apply to single-answer questions.
- evident: at least TWO wrong options are bad practice on their face, ruled out with no \
Claude-specific knowledge (repeating the rule in capitals or marking it CRITICAL, silently \
dropping data or errors, adding memory/threads/hardware, a 1-10 self-rating, freezing or \
retiring the work, deleting tests or monitoring, trusting an unreviewed source, asking the model \
to just try harder).
- read-the-trace: the stem gives concrete evidence (a trace, log, error message, transcript, \
config, numbers, event list) and a tempting WRONG option is ruled out only by a specific detail \
in that evidence, which a reader who skims would miss.
- partial: a tempting WRONG option makes the visible symptom or error go away but loses a \
guarantee the question requires (schema conformance, correctness, completeness, safety, audit, \
cost bound). A plainly ineffective option is not partial.
- real-name-misused: a WRONG option is plausible because it uses a real API, SDK or Claude Code \
name (parameter, method, event, header, flag, hook, tool, field) in a role or place it does not have.

Reply with one JSON object only:
{"labels": [{"label": "<one of the labels>", "options": ["<letter of the wrong option it rests on>"], \
"why": "<at most 25 words>"}]}
Use {"labels": []} when none applies."""


def _clip(text, n):
    text = (text or "").strip()
    return text if len(text) <= n else text[:n] + " ..."


def content_hash(d):
    """What the labels depend on: everything the model is sent (`message`, which carries
    the type, options, feedback, key and explanation), the definitions, and the rule that
    filters near-twins. The model is not in it: `--model` is for a rerun you ask for."""
    basis = json.dumps([SYSTEM, NEAR_TWIN_MIN, message(d)], ensure_ascii=False)
    return hashlib.sha256(basis.encode()).hexdigest()[:16]


def message(d):
    correct = set(d["correct_response"])
    parts = [
        f"TYPE: {d['assessment_type']} ({len(correct)} correct)",
        "QUESTION:\n" + _clip(d.get("question") or d.get("stem"), 6000),
    ]
    opts = []
    for a in d["answers"]:
        mark = "CORRECT" if a["letter"] in correct else "WRONG"
        opts.append(
            f"{a['letter']}) [{mark}] {a['text']}\n   feedback: {_clip(a.get('feedback'), 600)}"
        )
    parts.append("OPTIONS:\n" + "\n".join(opts))
    parts.append("EXPLANATION:\n" + _clip(d.get("explanation"), 2000))
    return "\n\n".join(parts)


def twin_similarity(d, options):
    """The highest text similarity between one of `options` and a correct option."""
    text = {a["letter"]: a["text"].lower() for a in d["answers"]}
    return max(
        (
            difflib.SequenceMatcher(None, text[o], text[c]).ratio()
            for o in options
            for c in d["correct_response"]
            if o in text and c in text
        ),
        default=0.0,
    )


class BadReply(ValueError):
    """A reply that is JSON but not the shape asked for (retried like a malformed one)."""


def parse_labels(parsed, d):
    """The reply's labels that hold: a known label, wrong options only, one-clause only on a
    multi-select question, a near-twin only with shared wording. One entry per label.
    BadReply when the reply is not an object with a `labels` list."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("labels", []), list):
        raise BadReply(f"expected {{'labels': [...]}}, got {str(parsed)[:120]}")
    wrong = {a["letter"] for a in d["answers"]} - set(d["correct_response"])
    out = {}
    for item in parsed.get("labels") or []:
        if not isinstance(item, dict):
            continue
        label = item.get("label")
        if not isinstance(label, str) or label not in TAGS or label in out:
            continue
        if label == "one-clause" and d["assessment_type"] != "multi-select":
            continue
        raw = item.get("options")
        raw = raw if isinstance(raw, list) else [raw] if isinstance(raw, str) else []
        options = [o for o in raw if isinstance(o, str) and o in wrong]
        if label == "near-twin" and twin_similarity(d, options) < NEAR_TWIN_MIN:
            continue
        out[label] = {"label": label, "options": options, "why": str(item.get("why") or "")}
    return list(out.values())


def load_ledger(vault):
    path = os.path.join(vault, LEDGER_REL)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf8") as fh:
        return json.load(fh)


def write_ledger(vault, ledger):
    path = os.path.join(vault, LEDGER_REL)
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        json.dump(dict(sorted(ledger.items())), fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def select(docs, ledger, only=None, every=False):
    """The ids to send: `only`, else all with `every`, else the new or changed ones."""
    if only:
        return sorted(i for i in docs if i in only)
    if every:
        return sorted(docs)
    return sorted(
        i for i, d in docs.items()
        if i not in ledger or ledger[i].get("hash") != content_hash(d)
    )


PATTERN = "pattern/"
_FRONT = re.compile(r"---\n(.*?\n)---\n", re.S)
_TAGS_KEY = re.compile(r"^tags:[ \t]*(.*)\n", re.M)
_ITEM = re.compile(r"([ \t]*)- (.*)\n")


def _unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _tags_field(front):
    """The frontmatter's tags field: (start, end, values, raw items, indent), or None
    without one. Reads a block list (indented or not), a flow list `[a, b]` and a scalar
    (`a` or `a, b`)."""
    m = _TAGS_KEY.search(front)
    if not m:
        return None
    inline = m.group(1).strip()
    end, raws, indent = m.end(), [], "  "
    if inline and not inline.startswith("#"):
        inner = inline[1:-1] if inline.startswith("[") and inline.endswith("]") else inline
        raws = [v.strip() for v in inner.split(",") if v.strip()]
    else:
        pos, first = end, True
        while (item := _ITEM.match(front, pos)) is not None:
            if first:
                indent, first = item.group(1), False
            raws.append(item.group(2).strip())
            pos = end = item.end()
    return m.start(), end, [_unquote(r) for r in raws], raws, indent


def note_tags(text):
    """The tags of a note's frontmatter ([] without any); None without frontmatter."""
    m = _FRONT.match(text.replace("\r\n", "\n"))
    if not m:
        return None
    field = _tags_field(m.group(1))
    return field[2] if field else []


def edit_tags(text, add=(), remove=()):
    """The note with `add` appended to its frontmatter's tags and `remove` taken out, as
    (text, added, removed); line endings kept, the list rewritten as a block list with its
    own indentation (a flow or scalar list becomes one). (None, 0, 0) without frontmatter."""
    crlf = "\r\n" in text
    body = text.replace("\r\n", "\n")
    m = _FRONT.match(body)
    if not m:
        return None, 0, 0
    front = m.group(1)
    field = _tags_field(front)
    values, raws, indent = (field[2], field[3], field[4]) if field else ([], [], "  ")
    removed = [v for v in values if v in set(remove)]
    kept = [(v, r) for v, r in zip(values, raws) if v not in set(remove)]
    have = {v for v, _ in kept}
    new = [t for t in dict.fromkeys(add) if t not in have]
    if not new and not removed:
        return text, 0, 0
    items = [r for _, r in kept] + new
    block = "tags:\n" + "".join(f"{indent}- {r}\n" for r in items) if items else "tags: []\n"
    if field:
        front = front[: field[0]] + block + front[field[1]:]
    else:
        front = front + block
    body = "---\n" + front + "---\n" + body[m.end():]
    return (body.replace("\n", "\r\n") if crlf else body), len(new), len(removed)


def reconcile(entry, tags):
    """What to do with one note whose tags are `tags`, given its ledger entry: (tags to
    add, tags to remove, the entry's new `applied` and `rejected`). See the module doc."""
    desired = [PATTERN + x["label"] for x in entry.get("labels", [])]
    present = set(tags)
    applied = entry.get("applied")  # None: never applied by this rule (a seeded entry)
    gone = {t for t in applied or [] if t not in present}
    rejected = (set(entry.get("rejected", [])) - present) | (gone & set(desired))
    remove = [t for t in applied or [] if t in present and t not in desired]
    add = [t for t in desired if t not in present and t not in rejected]
    now = [t for t in desired if (t in present or t in add) and t not in rejected]
    return add, remove, now, sorted(rejected)


def apply_ledger(vault, ledger, notes, write=True):
    """Bring each note's `pattern/*` tags in line with its ledger entry (`reconcile`);
    the entries' `applied` and `rejected` are updated in `ledger`. Returns (notes
    changed, tags added, tags removed)."""
    changed = added = dropped = 0
    for qid, entry in sorted(ledger.items()):
        path = notes.get(qid)
        if not path:
            continue
        with open(path, encoding="utf8", newline="") as fh:
            old = fh.read()
        tags = note_tags(old)
        if tags is None:
            print(f"NO FRONTMATTER  {path}")
            continue
        add, remove, now, rejected = reconcile(entry, tags)
        for t in sorted(set(rejected) - set(entry.get("rejected", []))):
            print(f"REJECTED  {qid}: {t} (removed from the note by hand)")
        entry["applied"], entry["rejected"] = now, rejected
        if not entry["rejected"]:
            del entry["rejected"]
        if not add and not remove:
            continue
        new, n_add, n_remove = edit_tags(old, add, remove)
        changed += 1
        added += n_add
        dropped += n_remove
        detail = " ".join([*(f"+{t}" for t in add), *(f"-{t}" for t in remove)])
        print(f"TAGS  {os.path.relpath(path, vault)}: {detail}")
        if write:
            with open(path, "w", encoding="utf8", newline="") as fh:
                fh.write(new)
    return changed, added, dropped


async def classify(llm, model, docs, ids, concurrency, on_done):
    """Send each question in `ids`; call `on_done(id, labels)` per answer. Returns the ids
    that failed after MAX_TRIES."""
    from claude_exam.api.llm.ask import ask_json

    sem = asyncio.Semaphore(concurrency)
    failed = []

    async def one(qid):
        d = docs[qid]
        async with sem:
            for attempt in range(MAX_TRIES):
                try:
                    parsed, _ = await ask_json(
                        llm, model, message(d), system=SYSTEM, what="patterns", max_tokens=1500
                    )
                    labels = parse_labels(parsed, d)
                    break
                except Exception as exc:  # noqa: BLE001 - reported, retried next run
                    if attempt == MAX_TRIES - 1:
                        failed.append(qid)
                        print(f"FAIL  {qid}: {str(exc)[:200]}", flush=True)
                        return
                    await asyncio.sleep(2 * (attempt + 1))
        on_done(qid, labels)

    # One question's crash (a bug, not a reply) never takes the others' answers with it.
    for qid, result in zip(ids, await asyncio.gather(*(one(i) for i in ids), return_exceptions=True)):
        if isinstance(result, BaseException):
            failed.append(qid)
            print(f"FAIL  {qid}: {type(result).__name__}: {str(result)[:200]}", flush=True)
    return sorted(set(failed))


def main():
    args, flags = parse_flags(
        sys.argv[1:], {"--all", "--dry-run"}, valued={"--only", "--concurrency", "--model"}
    )
    if len(args) > 1:
        sys.exit(__doc__)
    vault = resolve_vault(args[0] if args else None)
    only = {i.strip() for v in flags.get("--only", []) for i in v.split(",") if i.strip()}
    concurrency = int((flags.get("--concurrency") or ["6"])[-1])
    model = (flags.get("--model") or [DEFAULT_MODEL])[-1]
    dry = "--dry-run" in flags

    docs = {}
    for path in raw_paths(vault):
        with open(path, encoding="utf8") as fh:
            d = json.load(fh)
        docs[d["id"]] = d
    unknown = only - set(docs)
    if unknown:
        sys.exit(f"no raw export for id(s): {', '.join(sorted(unknown))}")
    ledger = load_ledger(vault)
    ids = select(docs, ledger, only, "--all" in flags)
    print(f"{len(ids)} question(s) to classify, {len(ledger)} in the ledger", flush=True)

    failed = []
    if ids and not dry:
        from claude_exam.api.config import get_settings
        from claude_exam.api.llm.providers.ica.service import ica_service

        settings = get_settings()
        llm = ica_service(settings.ica_url, settings.ica_api_key)
        done = 0

        def on_done(qid, labels):
            nonlocal done
            # What was applied and rejected stays: `reconcile` compares it with the new labels.
            ledger[qid] = {**ledger.get(qid, {}), "hash": content_hash(docs[qid]), "labels": labels}
            done += 1
            if done % 25 == 0:  # a long run keeps what it has if it stops
                write_ledger(vault, ledger)
                print(f"{done}/{len(ids)}", flush=True)

        failed = asyncio.run(classify(llm, model, docs, ids, concurrency, on_done))
        write_ledger(vault, ledger)
    elif dry:
        for qid in ids:
            print(f"SEND  {qid}")

    changed, added, removed = apply_ledger(vault, ledger, existing_ids(vault), write=not dry)
    if not dry:
        write_ledger(vault, ledger)  # the entries' `applied` and `rejected`
    counts = {}
    for entry in ledger.values():
        for x in entry["labels"]:
            counts[x["label"]] = counts.get(x["label"], 0) + 1
    print(
        f"{'DRY RUN: ' if dry else ''}notes changed={changed} tags added={added} removed={removed} "
        f"failed={len(failed)} ledger counts={dict(sorted(counts.items()))}"
    )
    if (added or removed) and not dry:
        print("next: uv run python scripts/push_findings.py, then scripts/export_raw.py")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
