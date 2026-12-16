"""
Competitive Analysis Agent using LangGraph.

Multi-step agent that analyzes competitors:
1. Identifies key competitors
2. Analyzes each competitor's strengths/weaknesses
3. Generates competitive positioning recommendations

Usage:
    python agent.py --company "Notion" --industry "productivity software"
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --company "Slack" --industry "team communication"
"""

import argparse
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from agent_core.adapters import LangGraphAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


load_dotenv()

logger = get_logger(__name__)


class AnalysisState(TypedDict):
    messages: Annotated[list, add_messages]
    company: str
    industry: str
    competitors: list[str]
    competitor_analyses: dict[str, str]
    final_report: str


class CompetitiveAnalysisAgent(LangGraphAdapter):
    """Competitive Analysis Agent using LangGraph."""

    name = "Competitive Analysis Agent"
    description = "Multi-step agent that analyzes competitors and generates competitive positioning recommendations"
    version = "1.0.0"
    framework = "langgraph"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    @property
    def state_schema(self) -> type:
        return AnalysisState

    def build_graph(self) -> StateGraph:
        graph = StateGraph(self.state_schema)

        def identify_competitors(state: AnalysisState) -> AnalysisState:
            llm = get_llm(self.config, temperature=0)
            response = llm.invoke([
                SystemMessage(content="You are a market research analyst. List exactly 5 main competitors as a comma-separated list. Nothing else."),
                HumanMessage(content=f"Company: {state['company']}\nIndustry: {state['industry']}\n\nList 5 main competitors:"),
            ])
            competitors = [c.strip() for c in response.content.split(",")][:5]
            logger.info(f"Identified competitors: {competitors}")
            return {"competitors": competitors, "messages": [response]}

        def analyze_competitor(state: AnalysisState) -> AnalysisState:
            llm = get_llm(self.config, temperature=0)
            analyses = {}

            for competitor in state["competitors"]:
                response = llm.invoke([
                    SystemMessage(content="Provide a concise competitive analysis in 100 words covering: main products, strengths (2), weaknesses (2), pricing model, target market."),
                    HumanMessage(content=f"Analyze {competitor} vs {state['company']} in {state['industry']}:"),
                ])
                analyses[competitor] = response.content

            logger.info(f"Analyzed {len(analyses)} competitors")
            return {"competitor_analyses": analyses}

        def generate_report(state: AnalysisState) -> AnalysisState:
            llm = get_llm(self.config, temperature=0)

            analyses_text = "\n\n".join(
                f"**{name}:**\n{analysis}"
                for name, analysis in state["competitor_analyses"].items()
            )

            response = llm.invoke([
                SystemMessage(content=f"""You are a strategic consultant. Create a competitive analysis report with:
1. Executive Summary (3 sentences)
2. Competitive Landscape Table (company, strength, weakness, price)
3. Market Gaps & Opportunities (3 bullet points)
4. Strategic Recommendations for {state["company"]} (5 action items)
5. Threat Assessment (High/Medium/Low for each competitor)"""),
                HumanMessage(content=f"Company: {state['company']}\nIndustry: {state['industry']}\n\nCompetitor analyses:\n{analyses_text}"),
            ])

            return {"final_report": response.content, "messages": [response]}

        graph = StateGraph(self.state_schema)
        graph.add_node("identify", identify_competitors)
        graph.add_node("analyze", analyze_competitor)
        graph.add_node("report", generate_report)
        graph.set_entry_point("identify")
        graph.add_edge("identify", "analyze")
        graph.add_edge("analyze", "report")
        graph.add_edge("report", END)

        return graph.compile()

    def map_input_to_state(self, input: AgentInput) -> dict:
        return {
            "messages": [],
            "company": input.query,
            "industry": input.context.get("industry", "software"),
            "competitors": [],
            "competitor_analyses": {},
            "final_report": "",
        }

    def map_state_to_output(self, state: dict) -> AgentOutput:
        report = state.get("final_report", "")
        competitors = state.get("competitors", [])

        output_text = report
        if competitors:
            output_text = f"🏢 Competitors identified: {', '.join(competitors)}\n\n" + report

        return AgentOutput(
            result=output_text,
            success=bool(report),
            metadata={
                "company": state.get("company"),
                "industry": state.get("industry"),
                "competitors": competitors,
            },
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_competitive_analysis_cli():
    """Create CLI with competitive analysis specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="competitive-analysis-agent",
        help="Competitive Analysis Agent - Analyzes competitors and generates positioning recommendations",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = CompetitiveAnalysisAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        company: str = typer.Option("Notion", "--company", "-c", help="Company to analyze"),
        industry: str = typer.Option("productivity and collaboration software", "--industry", "-i", help="Industry"),
        model: str = typer.Option(config.default_model, "--model", "-m", help="LLM model"),
        temperature: float = typer.Option(config.temperature, "--temperature", "-t", help="Temperature"),
        provider: str = typer.Option(config.provider.value, "--provider", "-p", help="LLM provider"),
        verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
        json_output: bool = typer.Option(False, "--json", "-j", help="JSON output"),
    ):
        from agent_core.config import get_config, LLMProvider

        cfg = get_config()
        cfg.default_model = model
        cfg.temperature = temperature
        try:
            cfg.provider = LLMProvider(provider.lower())
        except ValueError:
            console.print(f"[red]Invalid provider: {provider}[/red]")
            raise typer.Exit(1)

        if verbose:
            cfg.log_level = "DEBUG"

        from agent_core.logging import setup_logging
        setup_logging(cfg.log_level)

        # Create fresh agent with updated config
        agent = CompetitiveAnalysisAgent(config=cfg)

        input = AgentInput(
            query=company,
            context={"industry": industry},
        )

        console.print(f"[bold cyan]Analyzing competitive landscape for {company}...[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]COMPETITIVE ANALYSIS REPORT[/bold green]")
                console.print("=" * 60)
                console.print(output.result)
            else:
                console.print(f"[red]Error:[/red] {output.error}")
                raise typer.Exit(1)

    @app.command("info")
    def info():
        """Show agent information."""
        from rich.table import Table
        table = Table(title=f"{agent.name} v{agent.version}")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="white")
        table.add_row("Name", agent.name)
        table.add_row("Description", agent.description)
        table.add_row("Version", agent.version)
        table.add_row("Framework", agent.framework)
        table.add_row("Default Model", config.default_model)
        console.print(table)

    return app


app = create_competitive_analysis_cli()


if __name__ == "__main__":
    app()