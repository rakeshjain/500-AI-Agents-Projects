"""
Social Media Content Agent using CrewAI.

Generates platform-optimized content (Twitter/X, LinkedIn, Instagram)
from a topic or article URL.

Usage:
    python agent.py --topic "The rise of AI agents in 2025"
    python agent.py --topic "New product launch: CloudSync Pro v3" --brand "CloudSync"
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --topic "AI trends"
"""

import argparse
from typing import Any, List

from crewai import Agent as CrewAIAgent, Crew, Process, Task as CrewAITask

from agent_core.adapters import CrewAIAdapter, create_agent, create_task
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)

SUPPORTED_PLATFORMS = ["twitter", "linkedin", "instagram", "facebook", "threads"]


class SocialMediaAgent(CrewAIAdapter):
    """Social Media Content Agent using CrewAI."""

    name = "Social Media Content Agent"
    description = "Generates platform-optimized content (Twitter/X, LinkedIn, Instagram) from a topic or article URL"
    version = "1.0.0"
    framework = "crewai"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_crew(self) -> Crew:
        llm = get_llm(self.config, temperature=0.7)

        # Social Media Strategist
        strategist = create_agent(
            role="Social Media Strategist",
            goal="Analyze the topic and define the key message, target audience, and tone for each platform",
            backstory="Award-winning social media strategist who has grown 50+ brand accounts to 100k+ followers.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Social Media Copywriter
        writer = create_agent(
            role="Social Media Copywriter",
            goal="Write engaging, platform-optimized content that drives engagement",
            backstory="Viral content creator with expertise in platform-specific formats, hashtags, and hooks.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Strategy Task
        strategy_task = create_task(
            description="""Analyze this topic for social media: "{topic}"
Brand: {brand}
Platforms: {platforms}
Define: core message, target audience, emotional hook, 5 relevant hashtags.""",
            agent=strategist,
            expected_output="Content strategy: message, audience, hook, and hashtags",
        )

        # Writing Task
        writing_task = create_task(
            description="""Write social media posts for: {platforms}
Topic: {topic}. Brand: {brand}.

For each platform:
- Twitter/X: 2 tweet variations (under 280 chars each) + thread opener
- LinkedIn: Professional post (150-200 words) with storytelling hook
- Instagram: Caption (100-150 words) + 15 hashtags
- Facebook: Engaging post (100-200 words) with call-to-action
- Threads: Conversational post (under 500 chars) with thread structure

Make them platform-native — Twitter punchy, LinkedIn thoughtful, Instagram visual.""",
            agent=writer,
            expected_output="Platform-optimized posts for all requested platforms",
            context=[strategy_task],
        )

        crew = Crew(
            agents=[strategist, writer],
            tasks=[strategy_task, writing_task],
            process=Process.sequential,
            verbose=self.config.crewai_verbose,
        )

        return crew

    def map_input_to_kickoff(self, input: AgentInput) -> dict[str, Any]:
        topic = input.query
        brand = input.context.get("brand", "")
        platforms_raw = input.context.get("platforms", "twitter,linkedin,instagram")

        # Parse and validate platforms
        platforms = [p.strip().lower() for p in platforms_raw.split(",")]
        platforms = [p for p in platforms if p in SUPPORTED_PLATFORMS]
        if not platforms:
            platforms = ["twitter", "linkedin", "instagram"]

        return {
            "topic": topic,
            "brand": brand or "General",
            "platforms": ", ".join(platforms),
        }

    def map_result_to_output(self, result: Any) -> AgentOutput:
        content = str(result) if result else ""
        return AgentOutput(
            result=content,
            success=bool(content),
            metadata={"platforms": "social-media"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_social_media_cli():
    """Create CLI with social media specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="social-media-agent",
        help="Social Media Content Agent - Generates platform-optimized content for Twitter/X, LinkedIn, Instagram, Facebook, Threads",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = SocialMediaAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        topic: str = typer.Option("How AI is transforming software development in 2025", "--topic", help="Content topic"),
        brand: str = typer.Option("", "--brand", help="Brand name (optional)"),
        platforms: str = typer.Option("twitter,linkedin,instagram", "--platforms", help="Comma-separated platforms"),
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
        agent = SocialMediaAgent(config=cfg)

        input = AgentInput(
            query=topic,
            context={"brand": brand, "platforms": platforms},
        )

        platform_list = [p.strip() for p in platforms.split(",")]
        console.print(f"[bold cyan]Generating content for: {', '.join(platform_list)}[/bold cyan]")
        console.print(f"[dim]Topic: {topic}[/dim]\n")

        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]SOCIAL MEDIA CONTENT[/bold green]")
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

    @app.command("platforms")
    def list_platforms():
        """List supported platforms."""
        from rich.table import Table
        table = Table(title="Supported Platforms")
        table.add_column("Platform", style="cyan")
        table.add_column("Format", style="white")
        for platform, fmt in {
            "twitter": "2 tweet variations + thread opener (280 chars)",
            "linkedin": "Professional post 150-200 words",
            "instagram": "Caption 100-150 words + 15 hashtags",
            "facebook": "Engaging post 100-200 words + CTA",
            "threads": "Conversational post + thread structure",
        }.items():
            table.add_row(platform, fmt)
        console.print(table)

    return app


app = create_social_media_cli()


if __name__ == "__main__":
    app()