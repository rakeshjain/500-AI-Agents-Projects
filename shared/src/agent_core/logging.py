"""
Structured logging setup for agents.

Provides consistent log formatting with optional secret redaction.
"""

import logging
import sys
from typing import Any
from functools import wraps

from rich.logging import RichHandler
from rich.console import Console

from agent_core.config import get_config
from agent_core.utils import redact_secrets


_console = Console(stderr=True)
_logger_cache: dict[str, logging.Logger] = {}


class SecretRedactingFormatter(logging.Formatter):
    """Formatter that redacts secrets from log messages."""

    def __init__(self, redact: bool = True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.redact = redact

    def format(self, record: logging.LogRecord) -> str:
        if self.redact and hasattr(record, "msg"):
            record.msg = redact_secrets(str(record.msg))
            if record.args:
                record.args = tuple(redact_secrets(str(arg)) for arg in record.args)
        return super().format(record)


def setup_logging(level: str = "INFO", redact_secrets_flag: bool = True) -> None:
    """
    Configure root logger with Rich handler.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        redact_secrets_flag: Whether to redact secrets from logs
    """
    config = get_config()
    effective_redact = redact_secrets_flag and config.redact_secrets_in_logs

    # Clear existing handlers
    root_logger = logging.getLogger()
    root_logger.handlers.clear()

    # Create rich handler
    handler = RichHandler(
        console=_console,
        show_time=True,
        show_level=True,
        show_path=False,
        rich_tracebacks=True,
        tracebacks_show_locals=False,
        markup=True,
    )

    # Set formatter with optional secret redaction
    if effective_redact:
        handler.setFormatter(SecretRedactingFormatter(redact=True, fmt="%(message)s"))
    else:
        handler.setFormatter(logging.Formatter(fmt="%(message)s"))

    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Reduce noise from third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.WARNING)
    logging.getLogger("crewai").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for the given name.

    Uses caching to avoid duplicate loggers.
    """
    if name not in _logger_cache:
        logger = logging.getLogger(name)
        _logger_cache[name] = logger
    return _logger_cache[name]


def log_agent_call(logger: logging.Logger | None = None):
    """
    Decorator to log agent method calls with timing.

    Usage:
        @log_agent_call()
        def run(self, input):
            ...
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            log = logger or get_logger(func.__module__)
            start_time = __import__("time").perf_counter()
            log.debug(f"Calling {func.__name__}", extra={"args": str(args)[:200], "kwargs": str(kwargs)[:200]})
            try:
                result = func(*args, **kwargs)
                elapsed = (__import__("time").perf_counter() - start_time) * 1000
                log.debug(f"{func.__name__} completed in {elapsed:.0f}ms")
                return result
            except Exception as e:
                elapsed = (__import__("time").perf_counter() - start_time) * 1000
                log.error(f"{func.__name__} failed after {elapsed:.0f}ms: {e}")
                raise
        return wrapper
    return decorator


class LogContext:
    """
    Context manager for adding structured context to logs.

    Usage:
        with LogContext(request_id="123", user_id="456"):
            logger.info("Processing request")
    """

    def __init__(self, **context: Any):
        self.context = context
        self.old_factory = logging.getLogRecordFactory()

    def __enter__(self):
        def record_factory(*args, **kwargs):
            record = self.old_factory(*args, **kwargs)
            for key, value in self.context.items():
                setattr(record, key, value)
            return record
        logging.setLogRecordFactory(record_factory)

    def __exit__(self, *args):
        logging.setLogRecordFactory(self.old_factory)