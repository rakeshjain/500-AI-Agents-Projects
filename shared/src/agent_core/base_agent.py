"""
Abstract base agent class and standard I/O types.

All agents should inherit from BaseAgent or use framework-specific adapters.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from datetime import datetime

from agent_core.config import AgentConfig, get_config
from agent_core.logging import get_logger
from agent_core.errors import AgentError
from agent_core.validation import ValidationResult, validate_input


@dataclass
class AgentInput:
    """Standard input for all agents."""

    query: str
    context: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def __post_init__(self):
        if not self.query or not self.query.strip():
            raise ValueError("query cannot be empty")


@dataclass
class AgentOutput:
    """Standard output for all agents."""

    result: str
    success: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tokens_used: int | None = None
    latency_ms: int | None = None
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "result": self.result,
            "success": self.success,
            "error": self.error,
            "metadata": self.metadata,
            "tokens_used": self.tokens_used,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp.isoformat(),
        }


class BaseAgent(ABC):
    """
    Abstract base class for all agents.

    Provides common functionality:
    - Configuration management
    - Structured logging
    - Input validation
    - Error handling (fail-closed)
    - Telemetry integration
    """

    name: str
    description: str
    version: str = "1.0.0"

    def __init__(self, config: AgentConfig | None = None):
        self.config = config or get_config()
        self.logger = get_logger(self.name)
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate agent-specific configuration."""
        if not self.name:
            raise ValueError("Agent must have a name")
        if not self.description:
            raise ValueError("Agent must have a description")

    @abstractmethod
    def run(self, input: AgentInput) -> AgentOutput:
        """
        Execute the agent with the given input.

        Args:
            input: Validated agent input

        Returns:
            AgentOutput with result or error
        """
        pass

    @abstractmethod
    def validate_input(self, input: AgentInput) -> ValidationResult:
        """
        Validate agent-specific input requirements.

        Args:
            input: Raw agent input

        Returns:
            ValidationResult with any errors
        """
        pass

    def execute(self, input: AgentInput) -> AgentOutput:
        """
        Execute the agent with full validation and error handling.

        This is the main entry point that wraps run() with:
        - Input validation
        - Error handling (fail-closed)
        - Latency tracking
        - Telemetry
        """
        import time

        start_time = time.perf_counter()

        # Validate input
        validation = self.validate_input(input)
        if not validation.is_valid:
            return AgentOutput(
                result="",
                success=False,
                error=f"Input validation failed: {validation.errors}",
                latency_ms=int((time.perf_counter() - start_time) * 1000),
            )

        try:
            self.logger.info(f"Executing agent: {self.name}", extra={"query_preview": input.query[:100]})
            output = self.run(input)

            # Track latency
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            output.latency_ms = latency_ms

            if output.success:
                self.logger.info(f"Agent completed successfully", extra={"latency_ms": latency_ms})
            else:
                self.logger.warning(f"Agent returned error", extra={"error": output.error, "latency_ms": latency_ms})

            return output

        except Exception as e:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            return self.handle_error(e, latency_ms)

    def handle_error(self, error: Exception, latency_ms: int = 0) -> AgentOutput:
        """
        Handle errors with fail-closed behavior.

        If fail_closed_on_error is True, returns redacted error output.
        Otherwise, re-raises the exception.
        """
        self.logger.error(f"Agent error: {type(error).__name__}: {error}", exc_info=True)

        if self.config.fail_closed_on_error:
            redacted_error = "[REDACTED — processing failed]" if self.config.redact_secrets_in_logs else str(error)
            return AgentOutput(
                result="",
                success=False,
                error=redacted_error,
                latency_ms=latency_ms,
            )

        raise AgentError(f"Agent {self.name} failed: {error}") from error

    def __call__(self, query: str, **context) -> AgentOutput:
        """Convenience callable interface."""
        input = AgentInput(query=query, context=context)
        return self.execute(input)


class FrameworkAgent(BaseAgent):
    """
    Base class for framework-specific agents (LangGraph, CrewAI, etc.).

    Provides common framework integration patterns.
    """

    framework: str = "base"

    def get_llm(self):
        """Get configured LLM instance. Override in subclasses."""
        from agent_core.llm import get_llm
        return get_llm(self.config)