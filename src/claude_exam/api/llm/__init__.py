"""The provider-neutral model layer of the pipeline.

A pipeline step builds its messages, asks for one JSON object (`ask.ask_json`, or
`ask.ask_validated` with the repair loop) and validates what comes back. It only ever
talks to an `InterrogationService` (`service.py`); which provider answers is decided once,
by `providers.build_llm`. Provider details (the reply shape, structured-output support,
token reserves, how a refused reply format is reported) live in `providers/<name>/`.
"""
