"""
Custom exceptions and error handling for agents.
"""

from typing import Any


class AgentError(Exception):
    """Base exception for all agent errors."""

    def __init__(self, message: str, code: str = "AGENT_ERROR", details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class ConfigurationError(AgentError):
    """Raised when agent configuration is invalid."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, code="CONFIG_ERROR", details=details)


class ValidationError(AgentError):
    """Raised when input validation fails."""

    def __init__(self, message: str, field: str | None = None, details: dict[str, Any] | None = None):
        super().__init__(message, code="VALIDATION_ERROR", details=details)
        self.field = field


class ProviderError(AgentError):
    """Raised when LLM provider returns an error."""

    def __init__(self, message: str, provider: str, details: dict[str, Any] | None = None):
        super().__init__(message, code="PROVIDER_ERROR", details=details)
        self.provider = provider


class RateLimitError(AgentError):
    """Raised when rate limit is exceeded."""

    def __init__(self, message: str, retry_after: int | None = None, details: dict[str, Any] | None = None):
        super().__init__(message, code="RATE_LIMIT_ERROR", details=details)
        self.retry_after = retry_after


class TimeoutError(AgentError):
    """Raised when an operation times out."""

    def __init__(self, message: str, operation: str, timeout: float, details: dict[str, Any] | None = None):
        super().__init__(message, code="TIMEOUT_ERROR", details=details)
        self.operation = operation
        self.timeout = timeout


class ToolError(AgentError):
    """Raised when a tool/function call fails."""

    def __init__(self, message: str, tool_name: str, details: dict[str, Any] | None = None):
        super().__init__(message, code="TOOL_ERROR", details=details)
        self.tool_name = tool_name


class SecurityError(AgentError):
    """Raised when a security violation is detected."""

    def __init__(self, message: str, violation_type: str, details: dict[str, Any] | None = None):
        super().__init__(message, code="SECURITY_ERROR", details=details)
        self.violation_type = violation_type


def handle_agent_error(error: Exception, fail_closed: bool = True, redact_secrets: bool = True) -> dict[str, Any]:
    """
    Standard error handler for agent execution.

    Returns a dict suitable for AgentOutput construction.
    """
    if isinstance(error, AgentError):
        return {
            "success": False,
            "error": error.message if not redact_secrets else f"[{error.code}] {error.message}",
            "metadata": {"error_code": error.code, "details": error.details},
        }

    # Handle common external exceptions
    error_map = {
        "RateLimitError": ("RATE_LIMIT", "Rate limit exceeded"),
        "AuthenticationError": ("AUTH_ERROR", "Authentication failed"),
        "PermissionError": ("PERMISSION_ERROR", "Permission denied"),
        "ConnectionError": ("CONNECTION_ERROR", "Network connection failed"),
        "TimeoutError": ("TIMEOUT", "Operation timed out"),
        "ValueError": ("VALIDATION_ERROR", "Invalid value"),
        "KeyError": ("MISSING_KEY", "Required key not found"),
    }

    error_type = type(error).__name__
    code, message = error_map.get(error_type, ("UNKNOWN_ERROR", "An unexpected error occurred"))

    if fail_closed and redact_secrets:
        message = f"[{code}] Processing failed"
        details = {}
    else:
        details = {"original_error": str(error), "error_type": error_type}

    return {
        "success": False,
        "error": message,
        "metadata": {"error_code": code, "details": details},
    }
