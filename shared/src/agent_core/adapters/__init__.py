"""
Framework-specific adapters for integrating with BaseAgent.

Provides thin wrappers around LangGraph, CrewAI, LangChain, and LlamaIndex
to conform to the BaseAgent interface.
"""

from agent_core.adapters.langgraph_adapter import LangGraphAdapter

# Optional adapters (require extra dependencies)
try:
    from agent_core.adapters.crewai_adapter import CrewAIAdapter
except ImportError:
    CrewAIAdapter = None  # type: ignore

try:
    from agent_core.adapters.langchain_adapter import LangChainAdapter
except ImportError:
    LangChainAdapter = None  # type: ignore

try:
    from agent_core.adapters.llamaindex_adapter import LlamaIndexAdapter
except ImportError:
    LlamaIndexAdapter = None  # type: ignore

__all__ = [
    "LangGraphAdapter",
]

if CrewAIAdapter is not None:
    __all__.append("CrewAIAdapter")
if LangChainAdapter is not None:
    __all__.append("LangChainAdapter")
if LlamaIndexAdapter is not None:
    __all__.append("LlamaIndexAdapter")
