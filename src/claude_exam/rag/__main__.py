"""`uv run --extra rag python -m claude_exam.rag <command>`

  index [--rebuild] [--dry-run]       bring the index in line with the vault
  status                              model, counts, what the next index would redo
  search "<query>" [filters]          hybrid search; one hit per note
  similar <note id | path | title | chunk id> [filters]
  groups [--level note|chunk] [--wrong-only] [--threshold T] [--min-notes N] [--stats]
  distances [--by problem|capability|domain|category|objective|chapter] [--group G]
                                      cohesion, nearest groups, misfits, merge pairs,
                                      placement of ungrouped items

Filters: --kind (question, objective, chapter, problem, story, synthesis, overview, index),
--chapter, --objective, --section-kind (case, answer, option, misconception,
explainer, playthrough, resolution, notes, overview, section, synthesis), --wrong-only (wrong answer
options). Every command takes --json. `search`, `similar` and `groups` bring the index up
to date first unless --no-sync, which refuses an index built with another model or
dimensions.
"""

import argparse
import json
import logging
import sys

from claude_exam.rag.distances import BY, distances
from claude_exam.rag.embed import EmbedError, OllamaEmbedder
from claude_exam.rag.indexer import outdated, status_report, sync
from claude_exam.rag.search import MODES, groups, search, similar
from claude_exam.rag.settings import get_rag_settings
from claude_exam.rag.store import VaultIndex


def _filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kind")
    parser.add_argument(
        "--section-kind",
        help="case, answer, option, misconception, explainer, playthrough, resolution, notes, "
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

    d = sub.add_parser(
        "distances",
        parents=[common],
        help="how near the problem hubs, map domains, categories ... are",
    )
    d.add_argument("--by", choices=BY, default="problem")
    d.add_argument("--group", help="only what concerns this group")
    d.add_argument("--nearest", type=int, default=3)
    _filters(d)
    d.set_defaults(limit=30)
    return parser


def _print_hits(hits) -> None:
    for n, hit in enumerate(hits, 1):
        extra = f" · {hit.matches} chunks" if hit.matches > 1 else ""
        print(
            f"{n:2}. [{hit.score:.4f}] {hit.title} — {hit.section} ({hit.kind}{extra})"
        )
        print(f"    {hit.path}  #{hit.chunk_id}")
        print(f"    {hit.text}")


def _near(nears) -> str:
    return "; ".join(f"{n.group} {n.score:.3f}" for n in nears)


def _print_distances(report) -> None:
    print("stats:", report.stats)
    print(f"\n## Groups by {report.by} (cohesion, nearest)")
    for g in report.groups:
        print(f"  - {g.group} ({g.size}) cohesion {g.cohesion} · near: {_near(g.nearest)}")
    print("\n## Misfits (nearer another group than their own, left out)")
    for m in report.misfits:
        print(f"  - +{m.margin:.3f} {m.title} · {m.group} {m.own:.3f} → {m.best.group} {m.best.score:.3f}")
    print("\n## Closest pairs")
    for p in report.pairs:
        shared = f" · shared {len(p.shared)}" if p.shared else ""
        print(f"  - {p.score:.3f} {p.a} ~ {p.b}{shared}")
    print("\n## Ungrouped: nearest groups")
    for p in report.placements:
        flag = " · NO CLOSE GROUP" if p.no_close_group else ""
        print(f"  - {p.title}: {_near(p.nearest)}{flag}")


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
        rebuild, _ = outdated(index.meta(), settings.embed_model, settings.embed_dims)
        if args.command == "status":
            data = status_report(
                vault, index, settings.embed_model, settings.embed_dims
            )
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
        elif args.command == "distances":
            report = distances(
                index,
                vault,
                by=args.by,
                section_kind=args.section_kind,
                wrong_only=args.wrong_only,
                group=args.group,
                nearest=args.nearest,
                limit=args.limit,
            )
            if args.json:
                json.dump(report.as_dict(), out, indent=2, ensure_ascii=False)
            else:
                _print_distances(report)
            return 0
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
