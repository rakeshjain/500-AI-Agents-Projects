"""
LangChain adapter for BaseAgent interface.

Wraps LangChain agents/chains to conform to the BaseAgent interface.
"""

from typing import Any, Callable
from abc import abstractmethod

from langchain_core.runnables import Runnable
from langchain.agents import AgentExecutor

from agent_core.base_agent import FrameworkAgent, AgentInput, AgentOutput, ValidationResult
from agent_core.config import AgentConfig
from agent_core.logging import get_logger


class LangChainAdapter(FrameworkAgent):
    """
    Adapter for LangChain-based agents (chains, agents, runnables).

    Subclasses must implement:
    - build_runnable(): Returns a LangChain Runnable
    - map_input_to_runnable(): Convert AgentInput to runnable input
    - map_result_to_output(): Convert runnable result to AgentOutput
    """

    framework: str = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._runnable: Runnable | None = None
        self._runnable_lock = __import__("threading").Lock()

    @abstractmethod
    def build_runnable(self) -> Runnable:
        """Build and return the LangChain Runnable (chain, agent, etc.)."""
        pass

    @abstractmethod
    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        """Convert AgentInput to runnable input dictionary."""
        pass

    @abstractmethod
    def map_result_to_output(self, result: Any) -> AgentOutput:
        """Convert runnable result to AgentOutput."""
        pass

    def validate_input(self, input: AgentInput) -> ValidationResult:
        """Validate input before running."""
        from agent_core.validation import validate_agent_input
        return validate_agent_input(input)

    def get_runnable(self) -> Runnable:
        """Get or build the runnable (thread-safe)."""
        if self._runnable is None:
            with self._runnable_lock:
                if self._runnable is None:
                    self.logger.debug("Building LangChain runnable...")
                    self._runnable = self.build_runnable()
                    self.logger.debug("LangChain runnable built successfully")
        return self._runnable

    def run(self, input: AgentInput) -> AgentOutput:
        """Execute the runnable with the given input."""
        runnable = self.get_runnable()
        runnable_input = self.map_input_to_runnable(input)

        self.logger.debug("Invoking LangChain runnable", extra={"input_keys": list(runnable_input.keys())})
        result = runnable.invoke(runnable_input)

        return self.map_result_to_output(result)

    async def run_async(self, input: AgentInput) -> AgentOutput:
        """Execute the runnable asynchronously."""
        runnable = self.get_runnable()
        runnable_input = self.map_input_to_runnable(input)

        result = await runnable.ainvoke(runnable_input)
        return self.map_result_to_output(result)

    def stream(self, input: AgentInput):
        """Stream runnable execution."""
        runnable = self.get_runnable()
        runnable_input = self.map_input_to_runnable(input)

        for chunk in runnable.stream(runnable_input):
            yield chunk


class SimpleLangChainAdapter(LangChainAdapter):
    """
    Simplified adapter for standard LangChain chains.

    Provide a prompt template and LLM, or a full chain.
    """

    def __init__(
        self,
        name: str,
        description: str,
        chain: Runnable | None = None,
        prompt=None,
        llm=None,
        output_parser=None,
        input_mapper: Callable[[AgentInput], dict[str, Any]] | None = None,
        output_mapper: Callable[[Any], AgentOutput] | None = None,
        config: AgentConfig | None = None,
    ):
        self.name = name
        self.description = description
        self._provided_chain = chain
        self._prompt = prompt
        self._llm = llm
        self._output_parser = output_parser
        self._input_mapper = input_mapper or (lambda x: {"query": x.query, **x.context})
        self._output_mapper = output_mapper or (lambda r: AgentOutput(result=str(r)))
        super().__init__(config)

    def build_runnable(self) -> Runnable:
        if self._provided_chain:
            return self._provided_chain

        # Build chain from components
        from agent_core.llm import get_llm
        llm = self._llm or get_llm(self.config)

        chain = self._prompt | llm
        if self._output_parser:
            chain = chain | self._output_parser

        return chain

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        return self._input_mapper(input)

    def map_result_to_output(self, result: Any) -> AgentOutput:
        return self._output_mapper(result)


class LangChainAgentAdapter(LangChainAdapter):
    """
    Adapter for LangChain AgentExecutor (ReAct, OpenAI Functions, etc.).
    """

    def __init__(
        self,
        name: str,
        description: str,
        agent_executor: AgentExecutor | None = None,
        tools: list | None = None,
        llm=None,
        prompt=None,
        input_mapper: Callable[[AgentInput], dict[str, Any]] | None = None,
        output_mapper: Callable[[Any], AgentOutput] | None = None,
        config: AgentConfig | None = None,
        **agent_kwargs,
    ):
        self.name = name
        self.description = description
        self._provided_executor = agent_executor
        self._tools = tools or []
        self._llm = llm
        self._prompt = prompt
        self._input_mapper = input_mapper or (lambda x: {"input": x.query, **x.context})
        self._output_mapper = output_mapper or (lambda r: AgentOutput(result=r.get("output", str(r))))
        self._agent_kwargs = agent_kwargs
        super().__init__(config)

    def build_runnable(self) -> AgentExecutor:
        if self._provided_executor:
            return self._provided_executor

        from agent_core.llm import get_llm
        from langchain.agents import create_react_agent, AgentExecutor

        llm = self._llm or get_llm(self.config)

        if self._prompt:
            agent = create_react_agent(llm, self._tools, self._prompt)
        else:
            # Use default ReAct prompt
            from langchain import hub
            prompt = hub.pull("hwchase17/react")
            agent = create_react_agent(llm, self._tools, prompt)

        return AgentExecutor(
            agent=agent,
            tools=self._tools,
            verbose=self.config.crewai_verbose,  # Reuse verbose setting
            handle_parsing_errors=True,
            **self._agent_kwargs,
        )

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        return self._input_mapper(input)

    def map_result_to_output(self, result: Any) -> AgentOutput:
        return self._output_mapper(result)