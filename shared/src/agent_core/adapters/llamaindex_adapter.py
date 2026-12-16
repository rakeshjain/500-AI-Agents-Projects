"""
LlamaIndex adapter for BaseAgent interface.

Wraps LlamaIndex query engines and agents to conform to the BaseAgent interface.
"""

from typing import Any, Callable
from abc import abstractmethod

from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.chat_engine import BaseChatEngine

from agent_core.base_agent import FrameworkAgent, AgentInput, AgentOutput, ValidationResult
from agent_core.config import AgentConfig
from agent_core.logging import get_logger


class LlamaIndexAdapter(FrameworkAgent):
    """
    Adapter for LlamaIndex-based agents (query engines, chat engines).

    Subclasses must implement:
    - build_index(): Returns VectorStoreIndex or similar
    - build_query_engine(): Returns BaseQueryEngine (optional)
    - build_chat_engine(): Returns BaseChatEngine (optional)
    - map_input_to_query(): Convert AgentInput to query
    - map_response_to_output(): Convert response to AgentOutput
    """

    framework: str = "llamaindex"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._index: VectorStoreIndex | None = None
        self._query_engine: BaseQueryEngine | None = None
        self._chat_engine: BaseChatEngine | None = None
        self._init_lock = __import__("threading").Lock()

    @abstractmethod
    def build_index(self) -> VectorStoreIndex:
        """Build and return the LlamaIndex index."""
        pass

    def build_query_engine(self, index: VectorStoreIndex) -> BaseQueryEngine:
        """Build query engine from index (optional, for query-only agents)."""
        return index.as_query_engine(similarity_top_k=5)

    def build_chat_engine(self, index: VectorStoreIndex) -> BaseChatEngine:
        """Build chat engine from index (optional, for conversational agents)."""
        from llama_index.core.memory import ChatMemoryBuffer
        memory = ChatMemoryBuffer.from_defaults(token_limit=4096)
        return index.as_chat_engine(chat_mode="context", memory=memory, verbose=False)

    @abstractmethod
    def map_input_to_query(self, input: AgentInput) -> str:
        """Convert AgentInput to query string."""
        pass

    @abstractmethod
    def map_response_to_output(self, response: Any, input: AgentInput) -> AgentOutput:
        """Convert LlamaIndex response to AgentOutput."""
        pass

    def validate_input(self, input: AgentInput) -> ValidationResult:
        """Validate input before running."""
        from agent_core.validation import validate_agent_input
        return validate_agent_input(input)

    def get_index(self) -> VectorStoreIndex:
        """Get or build the index (thread-safe)."""
        if self._index is None:
            with self._init_lock:
                if self._index is None:
                    self.logger.debug("Building LlamaIndex...")
                    self._index = self.build_index()
                    self.logger.debug("LlamaIndex built successfully")
        return self._index

    def get_query_engine(self) -> BaseQueryEngine:
        """Get or build the query engine."""
        if self._query_engine is None:
            self._query_engine = self.build_query_engine(self.get_index())
        return self._query_engine

    def get_chat_engine(self) -> BaseChatEngine:
        """Get or build the chat engine."""
        if self._chat_engine is None:
            self._chat_engine = self.build_chat_engine(self.get_index())
        return self._chat_engine

    def run(self, input: AgentInput) -> AgentOutput:
        """Execute the query/chat engine with the given input."""
        query = self.map_input_to_query(input)

        # Determine which engine to use based on context
        use_chat = input.context.get("use_chat", False) or input.metadata.get("conversation_mode", False)

        if use_chat and self._chat_engine is not None:
            engine = self.get_chat_engine()
            self.logger.debug("Using chat engine", extra={"query": query[:100]})
            response = engine.chat(query)
        else:
            engine = self.get_query_engine()
            self.logger.debug("Using query engine", extra={"query": query[:100]})
            response = engine.query(query)

        return self.map_response_to_output(response, input)

    async def run_async(self, input: AgentInput) -> AgentOutput:
        """Execute asynchronously."""
        query = self.map_input_to_query(input)
        use_chat = input.context.get("use_chat", False)

        if use_chat:
            engine = self.get_chat_engine()
            response = await engine.achat(query)
        else:
            engine = self.get_query_engine()
            response = await engine.aquery(query)

        return self.map_response_to_output(response, input)

    def stream(self, input: AgentInput):
        """Stream response."""
        query = self.map_input_to_query(input)
        engine = self.get_query_engine()

        for token in engine.stream_query(query):
            yield token


class SimpleLlamaIndexAdapter(LlamaIndexAdapter):
    """
    Simplified adapter for standard LlamaIndex RAG agents.

    Provide documents or a directory to index, and optional custom engines.
    """

    def __init__(
        self,
        name: str,
        description: str,
        input_files: list[str] | None = None,
        input_dir: str | None = None,
        index: VectorStoreIndex | None = None,
        query_engine: BaseQueryEngine | None = None,
        chat_engine: BaseChatEngine | None = None,
        input_mapper: Callable[[AgentInput], str] | None = None,
        output_mapper: Callable[[Any, AgentInput], AgentOutput] | None = None,
        config: AgentConfig | None = None,
    ):
        self.name = name
        self.description = description
        self._input_files = input_files
        self._input_dir = input_dir
        self._provided_index = index
        self._provided_query_engine = query_engine
        self._provided_chat_engine = chat_engine
        self._input_mapper = input_mapper or (lambda x: x.query)
        self._output_mapper = output_mapper or self._default_output_mapper
        super().__init__(config)

    def _default_output_mapper(self, response: Any, input: AgentInput) -> AgentOutput:
        """Default response mapping with source citations."""
        result = str(response.response) if hasattr(response, "response") else str(response)

        # Add source citations if available
        sources = []
        if hasattr(response, "source_nodes"):
            for node in response.source_nodes:
                if hasattr(node, "metadata"):
                    meta = node.metadata
                    source = meta.get("file_path") or meta.get("source") or "Unknown"
                    if source not in sources:
                        sources.append(source)

        metadata = {}
        if sources:
            metadata["sources"] = sources

        return AgentOutput(result=result, metadata=metadata)

    def build_index(self) -> VectorStoreIndex:
        if self._provided_index:
            return self._provided_index

        from llama_index.core import SimpleDirectoryReader
        from agent_core.llm import get_llm
        from llama_index.core import Settings

        # Configure global settings
        Settings.llm = get_llm(self.config)
        Settings.chunk_size = self.config.llamaindex_chunk_size
        Settings.chunk_overlap = self.config.llamaindex_chunk_overlap

        if self._input_dir:
            reader = SimpleDirectoryReader(input_dir=self._input_dir)
        elif self._input_files:
            reader = SimpleDirectoryReader(input_files=self._input_files)
        else:
            raise ValueError("Either input_files or input_dir must be provided")

        documents = reader.load_data()
        self.logger.info(f"Loaded {len(documents)} documents")

        index = VectorStoreIndex.from_documents(documents)
        return index

    def build_query_engine(self, index: VectorStoreIndex) -> BaseQueryEngine:
        if self._provided_query_engine:
            return self._provided_query_engine
        return super().build_query_engine(index)

    def build_chat_engine(self, index: VectorStoreIndex) -> BaseChatEngine:
        if self._provided_chat_engine:
            return self._provided_chat_engine
        return super().build_chat_engine(index)

    def map_input_to_query(self, input: AgentInput) -> str:
        return self._input_mapper(input)

    def map_response_to_output(self, response: Any, input: AgentInput) -> AgentOutput:
        return self._output_mapper(response, input)


def create_rag_agent(
    name: str,
    description: str,
    documents_path: str,
    config: AgentConfig | None = None,
    **kwargs,
) -> SimpleLlamaIndexAdapter:
    """Factory function to create a RAG agent from a documents directory."""
    return SimpleLlamaIndexAdapter(
        name=name,
        description=description,
        input_dir=documents_path,
        config=config,
        **kwargs,
    )