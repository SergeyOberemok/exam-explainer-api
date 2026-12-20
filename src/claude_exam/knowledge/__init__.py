"""The knowledge graph over the question bank (`docs/narrative_knowledge_graph_report.md`).

`graph.py` builds it, in memory with NetworkX, from records other code stores (questions,
objectives, problem hubs, the capability map, tags, the entities a card draws). Nothing
here writes to the database. The package re-exports nothing: import from the module.
"""
