"""
Centralized configuration for all agents.

Loads from environment variables with AGENT_ prefix.
Supports multiple LLM providers via LLMProvider enum.
"""

from enum import Enum
from pathlib import Path
from typing import Any
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    """Supported LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OLLAMA = "ollama"


class AgentConfig(BaseSettings):
    """
    Global agent configuration.

    All settings can be overridden via environment variables with AGENT_ prefix.
    Example: AGENT_DEFAULT_MODEL=gpt-4o AGENT_TEMPERATURE=0.5
    """

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM Settings
    provider: LLMProvider = Field(default=LLMProvider.OPENAI, description="LLM provider")
    default_model: str = Field(default="gpt-4o-mini", description="Default model name")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(default=4096, gt=0, description="Max tokens per response")
    top_p: float = Field(default=1.0, ge=0.0, le=1.0, description="Nucleus sampling parameter")

    # Provider-specific settings
    openai_api_key: str | None = Field(default=None, description="OpenAI API key")
    anthropic_api_key: str | None = Field(default=None, description="Anthropic API key")
    google_api_key: str | None = Field(default=None, description="Google API key")
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama base URL")

    # Framework-specific settings
    langgraph_recursion_limit: int = Field(default=50, gt=0, description="LangGraph recursion limit")
    crewai_verbose: bool = Field(default=False, description="CrewAI verbose output")
    llamaindex_chunk_size: int = Field(default=512, gt=0, description="LlamaIndex chunk size")
    llamaindex_chunk_overlap: int = Field(default=50, ge=0, description="LlamaIndex chunk overlap")

    # Security settings
    fail_closed_on_error: bool = Field(default=True, description="Fail closed on errors (redact output)")
    redact_secrets_in_logs: bool = Field(default=True, description="Redact secrets from logs")
    max_input_length: int = Field(default=100000, gt=0, description="Max input characters")

    # Observability settings
    enable_telemetry: bool = Field(default=False, description="Enable OpenTelemetry tracing")
    otlp_endpoint: str = Field(default="http://localhost:4317", description="OTLP collector endpoint")
    log_level: str = Field(default="INFO", description="Log level (DEBUG, INFO, WARNING, ERROR)")

    # Rate limiting
    requests_per_minute: int = Field(default=60, gt=0, description="Max requests per minute")
    max_retries: int = Field(default=3, ge=0, description="Max retry attempts")
    retry_backoff_factor: float = Field(default=1.0, ge=0.0, description="Exponential backoff factor")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}")
        return upper

    @field_validator("provider", mode="before")
    @classmethod
    def validate_provider(cls, v: str | LLMProvider) -> LLMProvider:
        if isinstance(v, str):
            return LLMProvider(v.lower())
        return v

    def get_llm_kwargs(self) -> dict[str, Any]:
        """Get keyword arguments for LLM initialization."""
        return {
            "model": self.default_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }

    def get_provider_api_key(self) -> str | None:
        """Get the API key for the configured provider."""
        key_map = {
            LLMProvider.OPENAI: self.openai_api_key,
            LLMProvider.ANTHROPIC: self.anthropic_api_key,
            LLMProvider.GOOGLE: self.google_api_key,
            LLMProvider.OLLAMA: None,  # Ollama doesn't use API keys
        }
        return key_map.get(self.provider)


@lru_cache(maxsize=1)
def get_config() -> AgentConfig:
    """Get cached configuration instance."""
    return AgentConfig()


def reload_config() -> AgentConfig:
    """Force reload configuration (clears cache)."""
    get_config.cache_clear()
    return get_config()