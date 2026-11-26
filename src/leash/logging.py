"""Structured JSON logging with secret redaction.

All log output goes to **stderr**: when leash runs as a stdio MCP server, stdout
carries the JSON-RPC stream and must never receive log lines.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from typing import Any, TextIO

import structlog

from leash.audit.redact import Redactor
from leash.config import LoggingConfig, RedactionConfig

_redactor: Redactor | None = None


def _redact_processor(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    if _redactor is None:
        return event_dict
    redacted: MutableMapping[str, Any] = _redactor.redact(dict(event_dict))
    return redacted


class _CurrentStderr:
    """Writes to whatever ``sys.stderr`` is *now* (it may be swapped after configuration)."""

    def write(self, text: str) -> int:
        return sys.stderr.write(text)

    def flush(self) -> None:
        sys.stderr.flush()


def configure_logging(
    config: LoggingConfig | None = None,
    redaction: RedactionConfig | None = None,
    stream: TextIO | None = None,
) -> None:
    """Configure structlog + stdlib logging once per process."""
    global _redactor
    cfg = config or LoggingConfig()
    _redactor = Redactor(redaction or RedactionConfig())
    level = logging.getLevelNamesMapping()[cfg.level]
    out: Any = stream or _CurrentStderr()

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if cfg.json_output
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            _redact_processor,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=out),
        cache_logger_on_first_use=False,
    )
    logging.basicConfig(level=max(level, logging.WARNING), stream=out, force=True)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound structured logger."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
