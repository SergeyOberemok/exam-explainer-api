"""Logging for the API process and the pipeline scripts.

stdlib `logging` only. `configure_logging` puts one stdout handler on the `claude_exam`
logger (uvicorn's own loggers are left alone); text lines by default, JSON lines with
`LOG_FORMAT=json`. Questions of a job run at the same time, so every line carries the
job, question, step and attempt it belongs to: `bind(...)` sets them in context
variables (a task copies its context when it is created, so a question's task keeps its
own) and `ContextFilter` copies them onto each record.

Never log headers, `API_KEY` or the ICA key. Replies and prompts are long: log their
length at INFO, the text only at DEBUG, and cut it (`clip`).
"""

import json
import logging
import sys
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

_FIELDS = ("job_id", "question_id", "stage", "attempt")
_context: dict[str, ContextVar[str | None]] = {name: ContextVar(name, default=None) for name in _FIELDS}

LOGGER_NAME = "claude_exam"
_HANDLER_MARK = "_claude_exam_handler"
TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(ctx)s] %(message)s"


@contextmanager
def bind(**values: object) -> Generator[None]:
    """Set job_id / question_id / stage / attempt for the log lines written inside."""
    tokens = []
    for name, value in values.items():
        if name not in _context:
            raise ValueError(f"unknown log field {name!r}")
        tokens.append((_context[name], _context[name].set(None if value is None else str(value))))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def current() -> dict[str, str]:
    """The bound fields that are set."""
    return {name: v for name, var in _context.items() if (v := var.get()) is not None}


def clip(text: str | None, limit: int = 500) -> str:
    """`text` cut to `limit` characters, for a log line."""
    text = text or ""
    return text if len(text) <= limit else f"{text[:limit]}... [{len(text)} chars]"


class ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        fields = current()
        for name in _FIELDS:
            setattr(record, name, fields.get(name))
        record.ctx = " ".join(f"{k}={v}" for k, v in fields.items()) or "-"
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, object] = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        data.update(current())
        if record.exc_info:
            data["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


def configure_logging(level: str = "INFO", fmt: Literal["text", "json"] = "text") -> None:
    """Idempotent: calling it again replaces its own handler."""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    setattr(handler, _HANDLER_MARK, True)
    handler.addFilter(ContextFilter())
    handler.setFormatter(JsonFormatter() if fmt == "json" else logging.Formatter(TEXT_FORMAT))
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
