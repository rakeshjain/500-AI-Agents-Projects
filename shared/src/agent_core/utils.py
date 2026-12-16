"""
Common utilities for agents.
"""

import hashlib
import json
import os
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Secret patterns for redaction
SECRET_PATTERNS = [
    # API Keys
    (re.compile(r"(sk-[a-zA-Z0-9]{32,})"), "[REDACTED_OPENAI_KEY]"),
    (re.compile(r"(sk-ant-[a-zA-Z0-9_-]{95,})"), "[REDACTED_ANTHROPIC_KEY]"),
    (re.compile(r"(AIza[a-zA-Z0-9_-]{35})"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"(gh[pousr]_[a-zA-Z0-9]{36,})"), "[REDACTED_GITHUB_TOKEN]"),
    # Generic patterns
    (re.compile(r"(?i)(api[_-]?key|secret|password|token)['\"]?\s*[:=]\s*['\"]?([a-zA-Z0-9_-]{20,})"), r"\1=[REDACTED]"),
    # Bearer tokens
    (re.compile(r"(?i)bearer\s+([a-zA-Z0-9_-]{20,})"), "Bearer [REDACTED]"),
    # Database URLs
    (re.compile(r"(?i)(postgres|mysql|mongodb)://[^:]+:([^@]+)@"), r"\1://[REDACTED]@"),
]


def load_env(env_file: str | Path | None = None, override: bool = False) -> None:
    """
    Load environment variables from .env file.

    Args:
        env_file: Path to .env file (searches upward if None)
        override: Whether to override existing environment variables
    """
    if env_file:
        load_dotenv(env_file, override=override)
    else:
        # Search for .env in current and parent directories
        current = Path.cwd()
        for parent in [current] + list(current.parents):
            env_path = parent / ".env"
            if env_path.exists():
                load_dotenv(env_path, override=override)
                break


def redact_secrets(text: str) -> str:
    """
    Redact secrets from text.

    Args:
        text: Input text that may contain secrets

    Returns:
        Text with secrets redacted
    """
    if not text:
        return text

    result = text
    for pattern, replacement in SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def redact_dict(data: dict[str, Any], keys_to_redact: list[str] | None = None) -> dict[str, Any]:
    """
    Redact sensitive keys from a dictionary.

    Args:
        data: Dictionary to redact
        keys_to_redact: List of key names to redact (default: common secret keys)

    Returns:
        New dictionary with sensitive values redacted
    """
    default_keys = {
        "api_key", "apikey", "secret", "password", "token",
        "access_token", "refresh_token", "private_key", "secret_key",
        "auth", "authorization", "credential", "key",
    }
    redact_keys = set(keys_to_redact) | default_keys if keys_to_redact else default_keys

    result = {}
    for key, value in data.items():
        if key.lower() in redact_keys:
            result[key] = "[REDACTED]"
        elif isinstance(value, dict):
            result[key] = redact_dict(value, keys_to_redact)
        elif isinstance(value, list):
            result[key] = [
                redact_dict(item, keys_to_redact) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            result[key] = value
    return result


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """Truncate text to maximum length."""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def hash_content(content: str, algorithm: str = "sha256", length: int = 16) -> str:
    """Generate a short hash of content for caching/identification."""
    hasher = hashlib.new(algorithm)
    hasher.update(content.encode("utf-8"))
    return hasher.hexdigest()[:length]


def format_timestamp(dt: datetime | None = None, fmt: str = "%Y-%m-%d %H:%M:%S UTC") -> str:
    """Format datetime as string."""
    return (dt or datetime.utcnow()).strftime(fmt)


def parse_json_safely(text: str, default: Any = None) -> Any:
    """Parse JSON with fallback to default."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default


def safe_getattr(obj: Any, attr: str, default: Any = None) -> Any:
    """Safely get attribute with default."""
    try:
        return getattr(obj, attr, default)
    except Exception:
        return default


def ensure_list(value: Any) -> list:
    """Ensure value is a list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    return [value]


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def sanitize_filename(name: str, max_length: int = 200) -> str:
    """Sanitize string for use as filename."""
    # Remove invalid characters
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    # Truncate
    if len(name) > max_length:
        name = name[:max_length]
    # Remove leading/trailing dots and spaces
    name = name.strip(". ")
    return name or "unnamed"


@lru_cache(maxsize=128)
def get_env_var(name: str, default: str | None = None, required: bool = False) -> str | None:
    """Get environment variable with caching."""
    value = os.getenv(name, default)
    if required and value is None:
        raise ValueError(f"Required environment variable {name} not set")
    return value


def merge_dicts(*dicts: dict[str, Any]) -> dict[str, Any]:
    """Merge multiple dictionaries (later values override earlier)."""
    result = {}
    for d in dicts:
        if d:
            result.update(d)
    return result


class Timer:
    """Context manager for timing operations."""

    def __init__(self, name: str = "operation"):
        self.name = name
        self.start_time: float | None = None
        self.end_time: float | None = None

    def __enter__(self):
        import time
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        import time
        self.end_time = time.perf_counter()

    @property
    def elapsed_ms(self) -> int:
        """Get elapsed time in milliseconds."""
        if self.start_time is None or self.end_time is None:
            return 0
        return int((self.end_time - self.start_time) * 1000)

    @property
    def elapsed_seconds(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None or self.end_time is None:
            return 0.0
        return self.end_time - self.start_time


def format_duration(ms: int) -> str:
    """Format milliseconds as human-readable duration."""
    if ms < 1000:
        return f"{ms}ms"
    elif ms < 60000:
        return f"{ms / 1000:.1f}s"
    elif ms < 3600000:
        return f"{ms / 60000:.1f}m"
    else:
        return f"{ms / 3600000:.1f}h"
