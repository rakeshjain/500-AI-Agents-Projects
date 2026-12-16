"""
Framework-specific adapters for integrating with BaseAgent.

Provides thin wrappers around LangGraph, CrewAI, LangChain, and LlamaIndex
to conform to the BaseAgent interface.
"""

from agent_core.adapters.crewai_adapter import CrewAIAdapter
from agent_core.adapters.langchain_adapter import LangChainAdapter
from agent_core.adapters.langgraph_adapter import LangGraphAdapter
from agent_core.adapters.llamaindex_adapter import LlamaIndexAdapter

__all__ = [
    "LangGraphAdapter",
    "CrewAIAdapter",
    "LangChainAdapter",
    "LlamaIndexAdapter",
]
