"""
Travel Planner Agent using CrewAI.

Multi-agent crew that creates personalized travel itineraries:
- Destination Researcher: gathers destination info
- Activity Planner: creates day-by-day activities
- Budget Analyst: estimates costs

Usage:
    python agent.py --destination "Tokyo, Japan" --days 5 --budget 2000
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --destination "Paris, France" --days 7
"""

import argparse
from typing import Any

from crewai import Agent as CrewAIAgent, Crew, Process, Task as CrewAITask

from agent_core.adapters import CrewAIAdapter, create_agent, create_task
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)


class TravelPlannerAgent(CrewAIAdapter):
    """Travel Planner Agent using CrewAI."""

    name = "Travel Planner Agent"
    description = "Multi-agent crew that creates personalized travel itineraries with research, activities, and budget analysis"
    version = "1.0.0"
    framework = "crewai"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_crew(self) -> Crew:
        llm = get_llm(self.config, temperature=0.4)

        # Destination Researcher
        researcher = create_agent(
            role="Destination Researcher",
            goal=f"Research {{destination}} and provide key travel insights",
            backstory="Expert travel journalist who has visited 100+ countries. Knows the best hidden gems and practical tips.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Activity Planner
        planner = create_agent(
            role="Travel Itinerary Planner",
            goal=f"Create a detailed {{days}}-day itinerary for {{destination}}",
            backstory="Luxury travel consultant with 15 years of experience crafting personalized itineraries.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Budget Analyst
        budget_analyst = create_agent(
            role="Travel Budget Analyst",
            goal=f"Estimate realistic costs for the trip within ${{budget}} budget",
            backstory="Financial travel advisor who helps travelers maximize experiences within budget.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Research Task
        research_task = create_task(
            description="""Research {destination} for a {days}-day trip.
Cover: best time to visit, neighborhoods to stay in, must-see attractions,
local food scene, transportation tips, and cultural customs to know.
Traveler interests: {interests}""",
            agent=researcher,
            expected_output="Destination brief with key areas, attractions, food, and practical tips",
        )

        # Planning Task
        planning_task = create_task(
            description="""Create a {days}-day itinerary for {destination}.
Budget: ${budget} total. Interests: {interests}.
Include morning/afternoon/evening activities, specific restaurant recommendations,
and travel time between locations. Make it achievable and enjoyable.""",
            agent=planner,
            expected_output="Day-by-day {days}-day itinerary with activities, meals, and timing",
            context=[research_task],
        )

        # Budget Task
        budget_task = create_task(
            description="""Provide a budget breakdown for the {days}-day {destination} trip.
Total budget: ${budget}. Include: flights (estimate), accommodation, food, activities,
transportation. Flag if budget is tight and suggest adjustments.""",
            agent=budget_analyst,
            expected_output="Itemized budget breakdown with daily averages and money-saving tips",
            context=[research_task, planning_task],
        )

        crew = Crew(
            agents=[researcher, planner, budget_analyst],
            tasks=[research_task, planning_task, budget_task],
            process=Process.sequential,
            verbose=self.config.crewai_verbose,
        )

        return crew

    def map_input_to_kickoff(self, input: AgentInput) -> dict[str, Any]:
        return {
            "destination": input.query,
            "days": input.context.get("days", 7),
            "budget": input.context.get("budget", 3000),
            "interests": input.context.get("interests", "food, culture, history"),
        }

    def map_result_to_output(self, result: Any) -> AgentOutput:
        itinerary = str(result) if result else ""
        return AgentOutput(
            result=itinerary,
            success=bool(itinerary),
            metadata={"destination": "travel"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_travel_planner_cli():
    """Create CLI with travel-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="travel-planner-agent",
        help="Travel Planner Agent - Creates personalized travel itineraries with research, activities, and budget",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = TravelPlannerAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        destination: str = typer.Option("Tokyo, Japan", "--destination", "-d", help="Travel destination"),
        days: int = typer.Option(7, "--days", help="Number of days"),
        budget: float = typer.Option(3000, "--budget", "-b", help="Total budget in USD"),
        interests: str = typer.Option("food, culture, history", "--interests", "-i", help="Traveler interests"),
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
        agent = TravelPlannerAgent(config=cfg)

        input = AgentInput(
            query=destination,
            context={"days": days, "budget": budget, "interests": interests},
        )

        console.print(f"[bold cyan]Planning {days}-day trip to {destination} (Budget: ${budget})[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]TRAVEL ITINERARY[/bold green]")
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


app = create_travel_planner_cli()


if __name__ == "__main__":
    app()