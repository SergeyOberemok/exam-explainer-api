"""`uv run --extra rag python -m claude_exam.rag <command>`

  index [--rebuild] [--dry-run]       bring the index in line with the vault
  status                              model, counts, what the next index would redo
  search "<query>" [filters]          hybrid search; one hit per note
  similar <note id | path | title | chunk id> [filters]
  groups [--level note|chunk] [--wrong-only] [--threshold T] [--min-notes N] [--stats]

Filters: --kind (question, objective, chapter, story, synthesis, overview, index),
--chapter, --objective, --section-kind (case, answer, option, misconception,
playthrough, resolution, notes, overview, section, synthesis), --wrong-only (wrong answer
options). Every command takes --json. `search`, `similar` and `groups` bring the index up
to date first unless --no-sync, which refuses an index built with another model or
dimensions.
"""

import argparse
import json
import logging
import sys
from collections import Counter

from claude_exam.rag.embed import EmbedError, OllamaEmbedder
from claude_exam.rag.indexer import outdated, stale_files, sync
from claude_exam.rag.search import MODES, groups, search, similar
from claude_exam.rag.settings import get_rag_settings
from claude_exam.rag.store import VaultIndex


def _filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kind")
    parser.add_argument(
        "--section-kind",
        help="case, answer, option, misconception, playthrough, resolution, notes, "
        "overview, section, synthesis",
    )
    parser.add_argument("--wrong-only", action="store_true")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument(
        "--no-sync", action="store_true", help="do not update the index first"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m claude_exam.rag", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    # `--json` also after the command; SUPPRESS keeps an absent one from resetting it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser(
        "index", parents=[common], help="update the index from the vault"
    )
    index.add_argument(
        "--rebuild", action="store_true", help="drop the index and embed everything"
    )
    index.add_argument(
        "--dry-run", action="store_true", help="say what would change, write nothing"
    )

    sub.add_parser(
        "status", parents=[common], help="what the index holds and what changed since"
    )

    s = sub.add_parser("search", parents=[common], help="hybrid search")
    s.add_argument("query")
    s.add_argument("--chapter")
    s.add_argument("--objective")
    s.add_argument("--mode", choices=MODES, default="hybrid")
    s.add_argument(
        "--chunks", action="store_true", help="one hit per chunk, not per note"
    )
    s.add_argument(
        "--full", action="store_true", help="whole chunk text, not a snippet"
    )
    _filters(s)

    m = sub.add_parser(
        "similar",
        parents=[common],
        help="nearest notes to a note, or chunks to a chunk",
    )
    m.add_argument("ref")
    _filters(m)

    g = sub.add_parser("groups", parents=[common], help="cluster notes or chunks")
    g.add_argument("--level", choices=("note", "chunk"), default="note")
    g.add_argument("--chapter")
    g.add_argument("--objective")
    g.add_argument("--threshold", type=float)
    g.add_argument("--min-size", type=int, default=2)
    g.add_argument(
        "--min-notes", type=int, default=1, help="keep groups spanning this many notes"
    )
    g.add_argument(
        "--stats", action="store_true", help="only print the similarity distribution"
    )
    _filters(g)
    return parser


def _print_hits(hits) -> None:
    for n, hit in enumerate(hits, 1):
        extra = f" · {hit.matches} chunks" if hit.matches > 1 else ""
        print(
            f"{n:2}. [{hit.score:.4f}] {hit.title} — {hit.section} ({hit.kind}{extra})"
        )
        print(f"    {hit.path}  #{hit.chunk_id}")
        print(f"    {hit.text}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    settings = get_rag_settings()
    vault = settings.vault
    if not vault.is_dir():
        print(f"No vault at {vault} (set VAULT_PATH)", file=sys.stderr)
        return 2
    index = VaultIndex(settings.index_path, settings.embed_dims)
    embedder = OllamaEmbedder(
        settings.ollama_url,
        settings.embed_model,
        settings.embed_dims,
        settings.embed_batch,
        settings.embed_timeout,
    )
    out = sys.stdout
    try:
        meta = index.meta()
        rebuild, rechunk = outdated(meta, settings.embed_model, settings.embed_dims)
        if args.command == "status":
            changed, removed = stale_files(vault, index)
            rows = index.rows()
            if rebuild:
                pending = f"rebuild: {rebuild}"
            elif rechunk:
                pending = "re-chunk every file (new index or chunker version)"
            elif changed or removed:
                pending = "update the changed files"
            else:
                pending = ""
            data = {
                "vault": str(vault),
                "index": str(settings.index_path),
                "meta": meta,
                "pending": pending,
                "settings": {
                    "model": settings.embed_model,
                    "dims": settings.embed_dims,
                },
                "files": len(index.file_rows()),
                "chunks": len(rows),
                "by_kind": dict(Counter(r["kind"] for r in rows)),
                "by_section_kind": dict(Counter(r["section_kind"] for r in rows)),
                "changed_since": changed,
                "removed_since": removed,
            }
            if args.json:
                json.dump(data, out, indent=2, ensure_ascii=False)
            else:
                for key, value in data.items():
                    print(f"{key}: {value}")
            return 0

        if args.command == "index" or not getattr(args, "no_sync", False):
            report = sync(
                vault,
                index,
                embedder,
                rebuild=getattr(args, "rebuild", False),
                dry_run=getattr(args, "dry_run", False),
            )
            if args.command == "index":
                if args.json:
                    json.dump(report.as_dict(), out, indent=2, ensure_ascii=False)
                else:
                    print(
                        f"{'(dry run) ' if report.dry_run else ''}{report.files_seen} files: "
                        f"{len(report.files_changed)} changed, {len(report.files_removed)} removed; "
                        f"chunks: {report.chunks_embedded} to embed, {report.chunks_reused} reused, "
                        f"{report.chunks_deleted} deleted, {report.chunks_total} in the index "
                        f"({report.seconds}s){' · rebuilt: ' + report.rebuilt if report.rebuilt else ''}"
                    )
                for warning in report.warnings:
                    print(f"warning: {warning}", file=sys.stderr)
                return 0
            for warning in report.warnings:
                print(f"warning: {warning}", file=sys.stderr)
        elif rebuild:
            # Query vectors of another model or size cannot be compared with the index.
            print(
                f"error: the index needs a rebuild ({rebuild}); run without --no-sync "
                "or run `index`",
                file=sys.stderr,
            )
            return 1

        if args.command == "search":
            hits = search(
                index,
                embedder,
                args.query,
                kind=args.kind,
                chapter=args.chapter,
                objective=args.objective,
                section_kind=args.section_kind,
                wrong_only=args.wrong_only,
                limit=args.limit,
                mode=args.mode,
                per_note=not args.chunks,
                full=args.full,
            )
        elif args.command == "similar":
            hits = similar(
                index,
                args.ref,
                kind=args.kind,
                section_kind=args.section_kind,
                wrong_only=args.wrong_only,
                limit=args.limit,
            )
        else:
            found, stats = groups(
                index,
                level=args.level,
                kind=args.kind,
                chapter=args.chapter,
                objective=args.objective,
                section_kind=args.section_kind,
                wrong_only=args.wrong_only,
                threshold=args.threshold,
                min_size=args.min_size,
                min_notes=args.min_notes,
            )
            if args.json:
                payload = (
                    stats
                    if args.stats
                    else {"stats": stats, "groups": [g.as_dict() for g in found]}
                )
                json.dump(payload, out, indent=2, ensure_ascii=False)
                return 0
            print("stats:", stats)
            if args.stats:
                return 0
            for n, group in enumerate(found, 1):
                print(
                    f"\n## Group {n}: {group.size} members, cohesion {group.cohesion}"
                )
                for hit in group.members:
                    where = f" › {hit.section}" if args.level == "chunk" else ""
                    print(f"  - [{hit.score:.3f}] {hit.title}{where}")
                    if args.level == "chunk":
                        print(f"      {hit.text[:200]}")
            return 0

        if args.json:
            json.dump([h.as_dict() for h in hits], out, indent=2, ensure_ascii=False)
        else:
            _print_hits(hits)
        return 0
    except EmbedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        embedder.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
