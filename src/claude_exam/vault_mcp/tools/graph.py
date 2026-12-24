"""The knowledge graph: the relations around a hub, objective or question, and a chapter's
route."""

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from claude_exam.vault_mcp import graph_view
from claude_exam.vault_mcp.freshness import IndexGuard
from claude_exam.vault_mcp.tools.params import READ


def register(mcp: MCPServer, guard: IndexGuard) -> None:
    @mcp.tool(title="The knowledge graph around a hub, objective or question", annotations=READ)
    def graph(
        ref: Annotated[
            str | None,
            Field(
                description="A problem hub or learning objective, by key or title, or a question, by id or note title; omit for a summary."
            ),
        ] = None,
        reviewed_only: Annotated[
            bool, Field(description="Only reviewed relations (what the game may use).")
        ] = False,
    ) -> graph_view.GraphNodeOut | graph_view.GraphQuestionOut | graph_view.GraphSummaryOut:
        """The curated relations between problem hubs and between learning objectives
        (Wiki/relations.json, as the vault holds them, proposed ones included), seen from
        one hub or objective: each relation with its type, direction, why, status and
        evidence; a hub's nearest other hubs by the bank's own signals (confusions between
        their wrong answers, shared main objectives) and whether a relation joins them; its
        questions per chapter; its learning tier; its place on each chapter route. A question
        instead gives its links to other questions (the doors the game offers after an answer:
        type, line, why, the audit's verdict, whether the game serves it), the ones the audit
        dropped, its case (inputs and outputs), its explainer (the question in simple
        words, where written) and its place on a campaign: start here when a
        door in the game looks wrong. Without `ref`: counts by type and status,
        the objective tiers, any cycle, the hubs no relation touches, and the consistency
        findings (faults to fix before a push, warnings for the review), and the question links by type. The whys name fixes:
        study material, like the hubs' synthesis."""
        try:
            if ref:
                try:
                    return graph_view.node_view(guard.vault, ref, reviewed_only)
                except graph_view.GraphRefError:
                    if question := graph_view.question_view(guard.vault, ref):
                        return question
                    raise
            return graph_view.summary_view(guard.vault, reviewed_only)
        except graph_view.GraphRefError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(title="A chapter's route through its problem hubs", annotations=READ)
    def route(
        chapter: Annotated[
            str | None,
            Field(
                description="A chapter, by key or title (as `catalog` lists); omit for every chapter in brief."
            ),
        ] = None,
        reviewed_only: Annotated[
            bool,
            Field(
                description="True (default): the route the game serves; false: a preview with the proposed relations too."
            ),
        ] = True,
    ) -> graph_view.RouteOut | graph_view.RoutesSummaryOut:
        """The memory palace's walk through a chapter (knowledge graph phase 4, the code
        behind the game's /v2/game/routes/{chapter}): its problem hubs as stations, in a
        topological order of the relations between them (REQUIRES and ADVANCED_OF put the
        target first, LEADS_TO the source), ties by learning tier, then stage, then vault
        order; each station's questions there, tier, stage and the other chapters that hold
        it; the relations joining two stations with their why; the chapter's questions in no
        hub. Without `chapter`: each route's size and first stations, the chapters with one
        station or none, the hubs on no route. Use it to plan a study order, or to check
        that a relation under review orders the walk as it should. The whys name fixes:
        study material."""
        try:
            if chapter:
                return graph_view.route_view(guard.vault, chapter, reviewed_only)
            return graph_view.routes_summary(guard.vault, reviewed_only)
        except graph_view.GraphRefError as exc:
            raise ToolError(str(exc)) from exc
