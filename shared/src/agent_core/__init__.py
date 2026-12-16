"""
agent-core: Shared foundation for 500-AI-Agents-Projects.

Provides base classes, configuration, CLI, logging, and utilities
for consistent agent development across the repository.
"""

from agent_core.config import AgentConfig, LLMProvider
from agent_core.base_agent import BaseAgent, AgentInput, AgentOutput
from agent_core.cli import create_cli, standard_cli_options
from agent_core.logging import get_logger, setup_logging
from agent_core.errors import AgentError, ValidationError, ConfigurationError
from agent_core.validation import validate_input, ValidationResult
from agent_core.telemetry import setup_telemetry, trace_agent_call
from agent_core.llm import get_llm
from agent_core.utils import load_env, redact_secrets

__all__ = [
    "AgentConfig",
    "LLMProvider",
    "BaseAgent",
    "AgentInput",
    "AgentOutput",
    "create_cli",
    "standard_cli_options",
    "get_logger",
    "setup_logging",
    "AgentError",
    "ValidationError",
    "ConfigurationError",
    "validate_input",
    "ValidationResult",
    "setup_telemetry",
    "trace_agent_call",
    "get_llm",
    "load_env",
    "redact_secrets",
]

__version__ = "1.0.0"