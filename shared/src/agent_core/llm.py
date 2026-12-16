"""
Multi-provider LLM abstraction.

Provides a unified interface for creating LLM instances from different providers.
"""

from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent_core.config import AgentConfig, LLMProvider, get_config
from agent_core.errors import ConfigurationError

# Optional imports - only loaded when needed
_anthropic_available = False
_google_available = False
_ollama_available = False

try:
    from langchain_anthropic import ChatAnthropic
    _anthropic_available = True
except ImportError:
    pass

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    _google_available = True
except ImportError:
    pass

try:
    from langchain_ollama import ChatOllama
    _ollama_available = True
except ImportError:
    pass


def check_provider_available(provider: LLMProvider) -> bool:
    """Check if a provider's dependencies are installed."""
    if provider == LLMProvider.OPENAI:
        return True
    elif provider == LLMProvider.ANTHROPIC:
        return _anthropic_available
    elif provider == LLMProvider.GOOGLE:
        return _google_available
    elif provider == LLMProvider.OLLAMA:
        return _ollama_available
    return False


def get_llm(config: AgentConfig | None = None, **overrides) -> BaseChatModel:
    """
    Get a configured LLM instance.

    Args:
        config: AgentConfig instance (uses global config if None)
        **overrides: Override config values (model, temperature, etc.)

    Returns:
        Configured BaseChatModel instance

    Raises:
        ConfigurationError: If provider is not available or misconfigured
    """
    config = config or get_config()

    # Merge overrides
    model = overrides.get("model", config.default_model)
    temperature = overrides.get("temperature", config.temperature)
    max_tokens = overrides.get("max_tokens", config.max_tokens)
    top_p = overrides.get("top_p", config.top_p)

    provider = config.provider

    if not check_provider_available(provider):
        raise ConfigurationError(
            f"Provider {provider.value} not available. "
            f"Install required package: {_get_install_hint(provider)}"
        )

    api_key = config.get_provider_api_key()

    if provider == LLMProvider.OPENAI:
        if not api_key:
            raise ConfigurationError("OpenAI API key not configured (AGENT_OPENAI_API_KEY)")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            api_key=api_key,
        )

    elif provider == LLMProvider.ANTHROPIC:
        if not api_key:
            raise ConfigurationError("Anthropic API key not configured (AGENT_ANTHROPIC_API_KEY)")
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            api_key=api_key,
        )

    elif provider == LLMProvider.GOOGLE:
        if not api_key:
            raise ConfigurationError("Google API key not configured (AGENT_GOOGLE_API_KEY)")
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            max_output_tokens=max_tokens,
            top_p=top_p,
            google_api_key=api_key,
        )

    elif provider == LLMProvider.OLLAMA:
        return ChatOllama(
            model=model,
            temperature=temperature,
            num_predict=max_tokens,
            top_p=top_p,
            base_url=config.ollama_base_url,
        )

    raise ConfigurationError(f"Unknown provider: {provider}")


def _get_install_hint(provider: LLMProvider) -> str:
    """Get pip install hint for a provider."""
    hints = {
        LLMProvider.ANTHROPIC: "pip install 'agent-core[anthropic]'",
        LLMProvider.GOOGLE: "pip install 'agent-core[google]'",
        LLMProvider.OLLAMA: "pip install 'agent-core[ollama]'",
    }
    return hints.get(provider, "unknown provider")


@lru_cache(maxsize=4)
def get_cached_llm(provider: str, model: str, temperature: float) -> BaseChatModel:
    """
    Get a cached LLM instance.

    Useful for avoiding repeated initialization in long-running processes.
    Cache key: (provider, model, temperature)
    """
    config = get_config()
    config.provider = LLMProvider(provider)
    config.default_model = model
    config.temperature = temperature
    return get_llm(config)


def list_available_providers() -> list[LLMProvider]:
    """List all providers with available dependencies."""
    return [p for p in LLMProvider if check_provider_available(p)]


def get_provider_models(provider: LLMProvider) -> list[str]:
    """Get known models for a provider (for validation/UI)."""
    models = {
        LLMProvider.OPENAI: [
            "gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-4",
            "gpt-3.5-turbo", "gpt-3.5-turbo-16k",
        ],
        LLMProvider.ANTHROPIC: [
            "claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022",
            "claude-3-opus-20240229", "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307",
        ],
        LLMProvider.GOOGLE: [
            "gemini-1.5-pro", "gemini-1.5-flash",
            "gemini-1.0-pro", "gemini-1.0-pro-vision",
        ],
        LLMProvider.OLLAMA: [
            "llama3.1", "llama3.1:8b", "llama3.1:70b",
            "mistral", "mistral:7b", "codellama",
            "phi3", "phi3:mini", "gemma2",
        ],
    }
    return models.get(provider, [])
