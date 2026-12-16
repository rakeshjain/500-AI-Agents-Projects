"""
Web Research Agent using LangGraph + Tavily Search.

Searches the web for a given topic, synthesizes findings, and returns
a structured research report.

Usage:
    python agent.py
    python agent.py --query "latest advances in quantum computing"
    python agent.py --provider anthropic --model claude-3-5-haiku-20241022
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from agent_core.adapters import LangGraphAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger


logger = get_logger(__name__)


class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    search_results: list[dict]
    report: str


class WebResearchAgent(LangGraphAdapter):
    """Web Research Agent using LangGraph + Tavily."""

    name = "Web Research Agent"
    description = "Searches the web for a topic and synthesizes a structured research report"
    version = "1.0.0"
    framework = "langgraph"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._tavily_tool = None

    @property
    def state_schema(self) -> type:
        return ResearchState

    def _get_tavily_tool(self):
        """Lazy-load Tavily tool."""
        if self._tavily_tool is None:
            self._tavily_tool = TavilySearch(max_results=5)
        return self._tavily_tool

    def build_graph(self) -> StateGraph:
        graph = StateGraph(self.state_schema)

        def search_web(state: ResearchState) -> ResearchState:
            tool = self._get_tavily_tool()
            raw_results = tool.invoke(state["query"])
            if isinstance(raw_results, dict):
                results = raw_results.get("results", [])
            elif isinstance(raw_results, list):
                results = raw_results
            else:
                results = []
            logger.debug(f"Found {len(results)} search results")
            return {"search_results": results}

        def synthesize_report(state: ResearchState) -> ResearchState:
            llm = get_llm(self.config, temperature=0)

            results_text = "\n\n".join(
                f"Source: {r.get('url', 'N/A')}\nTitle: {r.get('title', 'N/A')}\nContent: {r.get('content', '')[:500]}"
                for r in state["search_results"]
            )

            messages = [
                SystemMessage(content="You are a research analyst. Synthesize the search results into a clear, structured report with: Summary, Key Findings (bullet points), and Sources."),
                HumanMessage(content=f"Research query: {state['query']}\n\nSearch results:\n{results_text}"),
            ]

            response = llm.invoke(messages)
            return {"report": response.content, "messages": [response]}

        graph.add_node("search", search_web)
        graph.add_node("synthesize", synthesize_report)
        graph.set_entry_point("search")
        graph.add_edge("search", "synthesize")
        graph.add_edge("synthesize", END)

        return graph.compile()

    def map_input_to_state(self, input: AgentInput) -> dict:
        return {
            "query": input.query,
            "messages": [],
            "search_results": [],
            "report": "",
        }

    def map_state_to_output(self, state: dict) -> AgentOutput:
        return AgentOutput(
            result=state.get("report", ""),
            success=bool(state.get("report")),
            metadata={"search_results_count": len(state.get("search_results", []))},
        )

    def validate_input(self, input: AgentInput) -> bool:
        from agent_core.validation import validate_agent_input
        result = validate_agent_input(input)
        return result.is_valid


# Create standardized CLI
app = create_cli(WebResearchAgent)


if __name__ == "__main__":
    app()