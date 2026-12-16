"""
LangGraph adapter for BaseAgent interface.

Wraps a LangGraph StateGraph to conform to the BaseAgent interface.
"""

from typing import Any, Callable
from abc import abstractmethod

from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph

from agent_core.base_agent import FrameworkAgent, AgentInput, AgentOutput, ValidationResult
from agent_core.config import AgentConfig
from agent_core.logging import get_logger


class LangGraphAdapter(FrameworkAgent):
    """
    Adapter for LangGraph-based agents.

    Subclasses must implement:
    - state_schema: The TypedDict for graph state
    - build_graph(): Returns compiled StateGraph
    - map_input_to_state(): Convert AgentInput to initial state
    - map_state_to_output(): Convert final state to AgentOutput
    """

    framework: str = "langgraph"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._graph: CompiledStateGraph | None = None
        self._graph_lock = __import__("threading").Lock()

    @property
    @abstractmethod
    def state_schema(self) -> type:
        """The TypedDict class defining the graph state."""
        pass

    @abstractmethod
    def build_graph(self) -> CompiledStateGraph:
        """Build and return the compiled LangGraph."""
        pass

    @abstractmethod
    def map_input_to_state(self, input: AgentInput) -> dict[str, Any]:
        """Convert AgentInput to initial graph state."""
        pass

    @abstractmethod
    def map_state_to_output(self, state: dict[str, Any]) -> AgentOutput:
        """Convert final graph state to AgentOutput."""
        pass

    def validate_input(self, input: AgentInput) -> ValidationResult:
        """Validate input before running graph."""
        from agent_core.validation import validate_agent_input
        return validate_agent_input(input)

    def get_graph(self) -> CompiledStateGraph:
        """Get or build the compiled graph (thread-safe)."""
        if self._graph is None:
            with self._graph_lock:
                if self._graph is None:
                    self.logger.debug("Building LangGraph...")
                    self._graph = self.build_graph()
                    self.logger.debug("LangGraph built successfully")
        return self._graph

    def run(self, input: AgentInput) -> AgentOutput:
        """Execute the LangGraph with the given input."""
        graph = self.get_graph()
        initial_state = self.map_input_to_state(input)

        # Add recursion limit from config
        config = {"recursion_limit": self.config.langgraph_recursion_limit}

        self.logger.debug("Invoking LangGraph", extra={"initial_keys": list(initial_state.keys())})
        final_state = graph.invoke(initial_state, config=config)

        return self.map_state_to_output(final_state)

    def stream(self, input: AgentInput):
        """Stream graph execution (yields intermediate states)."""
        graph = self.get_graph()
        initial_state = self.map_input_to_state(input)
        config = {"recursion_limit": self.config.langgraph_recursion_limit}

        for chunk in graph.stream(initial_state, config=config, stream_mode="values"):
            yield chunk

    def get_state_schema(self) -> type:
        """Get the state schema for external inspection."""
        return self.state_schema


class SimpleLangGraphAdapter(LangGraphAdapter):
    """
    Simplified adapter for single-node or linear graphs.

    Use this for agents with straightforward flow: input -> process -> output.
    """

    def __init__(
        self,
        name: str,
        description: str,
        process_fn: Callable[[dict[str, Any]], dict[str, Any]],
        state_schema: type,
        input_mapper: Callable[[AgentInput], dict[str, Any]],
        output_mapper: Callable[[dict[str, Any]], AgentOutput],
        config: AgentConfig | None = None,
    ):
        self.name = name
        self.description = description
        self._process_fn = process_fn
        self._state_schema = state_schema
        self._input_mapper = input_mapper
        self._output_mapper = output_mapper
        super().__init__(config)

    @property
    def state_schema(self) -> type:
        return self._state_schema

    def build_graph(self) -> CompiledStateGraph:
        graph = StateGraph(self.state_schema)

        def process_node(state: dict[str, Any]) -> dict[str, Any]:
            return self._process_fn(state)

        graph.add_node("process", process_node)
        graph.set_entry_point("process")
        graph.add_edge("process", END)

        return graph.compile()

    def map_input_to_state(self, input: AgentInput) -> dict[str, Any]:
        return self._input_mapper(input)

    def map_state_to_output(self, state: dict[str, Any]) -> AgentOutput:
        return self._output_mapper(state)