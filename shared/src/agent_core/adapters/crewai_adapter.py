"""
CrewAI adapter for BaseAgent interface.

Wraps a CrewAI Crew to conform to the BaseAgent interface.
"""

from abc import abstractmethod
from collections.abc import Callable
from typing import Any

from crewai import Agent as CrewAIAgent
from crewai import Crew, Process
from crewai import Task as CrewAITask

from agent_core.base_agent import AgentInput, AgentOutput, FrameworkAgent, ValidationResult
from agent_core.config import AgentConfig


class CrewAIAdapter(FrameworkAgent):
    """
    Adapter for CrewAI-based agents.

    Subclasses must implement:
    - build_crew(): Returns Crew instance
    - map_input_to_kickoff(): Convert AgentInput to crew kickoff inputs
    - map_result_to_output(): Convert crew result to AgentOutput
    """

    framework: str = "crewai"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._crew: Crew | None = None
        self._crew_lock = __import__("threading").Lock()

    @abstractmethod
    def build_crew(self) -> Crew:
        """Build and return the CrewAI Crew."""
        pass

    @abstractmethod
    def map_input_to_kickoff(self, input: AgentInput) -> dict[str, Any]:
        """Convert AgentInput to crew kickoff arguments."""
        pass

    @abstractmethod
    def map_result_to_output(self, result: Any) -> AgentOutput:
        """Convert crew result to AgentOutput."""
        pass

    def validate_input(self, input: AgentInput) -> ValidationResult:
        """Validate input before running crew."""
        from agent_core.validation import validate_agent_input
        return validate_agent_input(input)

    def get_crew(self) -> Crew:
        """Get or build the crew (thread-safe)."""
        if self._crew is None:
            with self._crew_lock:
                if self._crew is None:
                    self.logger.debug("Building CrewAI crew...")
                    self._crew = self.build_crew()
                    self.logger.debug("CrewAI crew built successfully")
        return self._crew

    def run(self, input: AgentInput) -> AgentOutput:
        """Execute the crew with the given input."""
        crew = self.get_crew()
        kickoff_inputs = self.map_input_to_kickoff(input)

        self.logger.debug("Kicking off crew", extra={"inputs": str(kickoff_inputs)[:200]})
        result = crew.kickoff(inputs=kickoff_inputs)

        return self.map_result_to_output(result)

    def run_async(self, input: AgentInput):
        """Execute the crew asynchronously."""
        crew = self.get_crew()
        kickoff_inputs = self.map_input_to_kickoff(input)

        # CrewAI doesn't have native async, run in thread pool
        import asyncio
        loop = asyncio.get_event_loop()
        return loop.run_in_executor(None, crew.kickoff, kickoff_inputs)


class SimpleCrewAIAdapter(CrewAIAdapter):
    """
    Simplified adapter for standard CrewAI workflows.

    Provide agents and tasks directly, or override build_crew for custom logic.
    """

    def __init__(
        self,
        name: str,
        description: str,
        agents: list[CrewAIAgent],
        tasks: list[CrewAITask],
        process: Process = Process.sequential,
        input_mapper: Callable[[AgentInput], dict[str, Any]] | None = None,
        output_mapper: Callable[[Any], AgentOutput] | None = None,
        config: AgentConfig | None = None,
        **crew_kwargs,
    ):
        self.name = name
        self.description = description
        self._agents = agents
        self._tasks = tasks
        self._process = process
        self._input_mapper = input_mapper or (lambda x: {"query": x.query, **x.context})
        self._output_mapper = output_mapper or (lambda r: AgentOutput(result=str(r)))
        self._crew_kwargs = crew_kwargs
        super().__init__(config)

    def build_crew(self) -> Crew:
        return Crew(
            agents=self._agents,
            tasks=self._tasks,
            process=self._process,
            verbose=self.config.crewai_verbose,
            **self._crew_kwargs,
        )

    def map_input_to_kickoff(self, input: AgentInput) -> dict[str, Any]:
        return self._input_mapper(input)

    def map_result_to_output(self, result: Any) -> AgentOutput:
        return self._output_mapper(result)


def create_agent(
    role: str,
    goal: str,
    backstory: str,
    llm=None,
    tools: list | None = None,
    verbose: bool = False,
    **kwargs,
) -> CrewAIAgent:
    """Factory function to create CrewAI agents with consistent defaults."""
    from agent_core.llm import get_llm
    return CrewAIAgent(
        role=role,
        goal=goal,
        backstory=backstory,
        llm=llm or get_llm(),
        tools=tools or [],
        verbose=verbose,
        **kwargs,
    )


def create_task(
    description: str,
    agent: CrewAIAgent,
    expected_output: str,
    context: list[CrewAITask] | None = None,
    **kwargs,
) -> CrewAITask:
    """Factory function to create CrewAI tasks with consistent defaults."""
    return CrewAITask(
        description=description,
        agent=agent,
        expected_output=expected_output,
        context=context or [],
        **kwargs,
    )
