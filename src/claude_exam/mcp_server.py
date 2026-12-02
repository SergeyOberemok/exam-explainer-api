"""`uv run --extra rag python -m claude_exam.mcp_server [--allow-writes]`

The `claude-exam-vault` MCP server (stdio) over the study vault and its search index
(`claude_exam.vault_mcp`). Read-only unless `--allow-writes`, which adds `update_note`
and `reindex` and lets reads bring the index up to date first; give it to one session
only (the vault's), since several processes writing one index can conflict.

stdout carries the protocol: everything else goes to stderr.
"""

import argparse
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m claude_exam.mcp_server", description=__doc__.split("\n\n")[1]
    )
    parser.add_argument(
        "--allow-writes",
        action="store_true",
        help="add update_note and reindex; sync the index before reads",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        from claude_exam.rag.embed import OllamaEmbedder
        from claude_exam.rag.settings import get_rag_settings
        from claude_exam.rag.store import VaultIndex
        from claude_exam.vault_mcp.server import build_server
    except ImportError as exc:
        print(
            f"claude-exam-vault needs the rag extra ({exc}): start it with "
            "`uv run --extra rag python -m claude_exam.mcp_server`",
            file=sys.stderr,
        )
        return 2

    settings = get_rag_settings()
    if not settings.vault.is_dir():
        print(f"No vault at {settings.vault} (set VAULT_PATH)", file=sys.stderr)
        return 2
    embedder = OllamaEmbedder(
        settings.ollama_url,
        settings.embed_model,
        settings.embed_dims,
        settings.embed_batch,
        settings.embed_timeout,
    )
    try:
        index = VaultIndex(settings.index_path, settings.embed_dims)
        build_server(
            settings.vault, index, embedder, allow_writes=args.allow_writes
        ).run()
    finally:
        embedder.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
