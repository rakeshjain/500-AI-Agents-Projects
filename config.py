"""
Shared LLM Configuration Module for 500 AI Agents Project.

Provides a unified interface to create LLM clients from multiple providers:
- OpenAI
- NVIDIA NIM (OpenAI-compatible)
- Anthropic
- Ollama (OpenAI-compatible)
- Custom OpenAI-compatible endpoints

Priority order for config:
1. Agent's local .env file (highest)
2. Project root .env file
3. Environment variables
4. Defaults (lowest)
"""

import os
from pathlib import Path
from typing import Optional, Literal
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from project root first, then agent local
# This allows root .env as fallback, agent .env as override

PROJECT_ROOT = Path(__file__).parent
AGENT_DIR = None  # Will be set by each agent's agent.py

# Load root .env
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Agent will call set_agent_dir() to load its local .env
def set_agent_dir(agent_dir: Path) -> None:
    """Call this from agent.py to load agent-specific .env (overrides root)."""
    global AGENT_DIR
    AGENT_DIR = agent_dir
    load_dotenv(agent_dir / ".env", override=True)


@dataclass
class LLMConfig:
    """Configuration for an LLM provider."""
    provider: Literal["openai", "nvidia", "anthropic", "ollama", "custom"]
    api_key: str
    api_base: str
    model: str
    temperature: float = 0
    max_tokens: Optional[int] = None


def get_llm_config(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0,
    max_tokens: Optional[int] = None,
    agent_specific: bool = True,
) -> LLMConfig:
    """
    Get LLM configuration from environment variables.
    
    Args:
        provider: Override provider (openai|nvidia|anthropic|ollama|custom)
        model: Override model name
        temperature: Sampling temperature
        max_tokens: Max output tokens
        agent_specific: If True, also check agent's local .env
    
    Returns:
        LLMConfig with resolved settings
    """
    # Determine provider
    provider = provider or os.getenv("LLM_PROVIDER", "openai").lower()
    
    if provider == "nvidia":
        api_key = os.getenv("NVIDIA_API_KEY", "")
        api_base = os.getenv("NVIDIA_API_BASE", "https://integrate.api.nvidia.com/v1")
        default_model = "meta/llama-3.1-70b-instruct"
    elif provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        api_base = os.getenv("ANTHROPIC_API_BASE", "https://api.anthropic.com")
        default_model = "claude-3-5-sonnet-20241022"
    elif provider == "ollama":
        api_key = os.getenv("OLLAMA_API_KEY", "ollama")  # Ollama doesn't require real key
        api_base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434/v1")
        default_model = "llama3.1:70b"
    elif provider == "custom":
        api_key = os.getenv("CUSTOM_API_KEY", "")
        api_base = os.getenv("CUSTOM_API_BASE", "")
        default_model = os.getenv("CUSTOM_DEFAULT_MODEL", "")
    else:  # openai
        api_key = os.getenv("OPENAI_API_KEY", "")
        api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
        default_model = "gpt-4o-mini"
    
    return LLMConfig(
        provider=provider,
        api_key=api_key,
        api_base=api_base,
        model=model or os.getenv(f"{provider.upper()}_DEFAULT_MODEL", default_model),
        temperature=temperature,
        max_tokens=max_tokens,
    )


def create_openai_llm(config: LLMConfig):
    """
    Create a langchain OpenAI-compatible LLM client.
    
    Works with: OpenAI, NVIDIA NIM, Ollama, Custom endpoints
    """
    from langchain_openai import ChatOpenAI
    
    if not config.api_key and config.provider != "ollama":
        raise ValueError(f"Missing API key for {config.provider}. Set {config.provider.upper()}_API_KEY in .env")
    
    return ChatOpenAI(
        model=config.model,
        api_key=config.api_key,
        base_url=config.api_base,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )


def create_anthropic_llm(config: LLMConfig):
    """Create a langchain Anthropic LLM client."""
    from langchain_anthropic import ChatAnthropic
    
    if not config.api_key:
        raise ValueError("Missing ANTHROPIC_API_KEY in .env")
    
    return ChatAnthropic(
        model=config.model,
        api_key=config.api_key,
        base_url=config.api_base,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )


def create_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0,
    max_tokens: Optional[int] = None,
) -> object:
    """
    Factory function to create LLM client based on provider.
    
    Usage in agent.py:
        from config import create_llm
        
        llm = create_llm()  # Uses LLM_PROVIDER from .env
        # or
        llm = create_llm(provider="nvidia", model="meta/llama-3.1-70b-instruct")
    """
    config = get_llm_config(provider, model, temperature, max_tokens)
    
    if config.provider == "anthropic":
        return create_anthropic_llm(config)
    elif config.provider in ("openai", "nvidia", "ollama", "custom"):
        return create_openai_llm(config)
    else:
        raise ValueError(f"Unknown provider: {config.provider}")


def print_llm_config() -> None:
    """Print current LLM configuration (for debugging)."""
    config = get_llm_config()
    print(f"LLM Provider: {config.provider}")
    print(f"Model: {config.model}")
    print(f"API Base: {config.api_base}")
    print(f"API Key: {'***' + config.api_key[-4:] if config.api_key else 'NOT SET'}")
