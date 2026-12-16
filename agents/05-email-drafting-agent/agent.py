"""
Email Drafting Agent using CrewAI.

A two-agent crew that drafts professional emails:
- Analyst agent: understands context and tone requirements
- Writer agent: drafts the final email

Usage:
    python agent.py
    python agent.py --context "Follow up on the Q3 proposal sent last week" --tone "professional" --recipient "client"
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --context "Meeting follow up"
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


class EmailDraftingAgent(CrewAIAdapter):
    """Email Drafting Agent using CrewAI."""

    name = "Email Drafting Agent"
    description = "A two-agent crew that drafts professional emails"
    version = "1.0.0"
    framework = "crewai"

    # Tone presets
    TONE_PRESETS = {
        "professional": "formal, courteous, and business-appropriate",
        "friendly": "warm, approachable, and conversational",
        "concise": "brief, direct, and to-the-point",
        "persuasive": "compelling, action-oriented, and convincing",
        "apologetic": "sincere, empathetic, and solution-focused",
        "follow-up": "polite, persistent, and value-adding",
    }

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_crew(self) -> Crew:
        llm = get_llm(self.config, temperature=0.3)

        # Analyst agent
        analyst = create_agent(
            role="Email Context Analyst",
            goal="Understand the email context, extract key points, and define the structure",
            backstory="You are an expert business communication analyst who distills complex situations into clear email requirements.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Writer agent
        writer = create_agent(
            role="Professional Email Writer",
            goal="Draft clear, concise, and effective professional emails",
            backstory="You are a professional copywriter specializing in business emails that get responses.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Task 1: Analyze context
        analyze_task = create_task(
            description="""Analyze this email requirement:
Context: {context}
Recipient: {recipient}
Desired tone: {tone}

Extract: purpose, key points to cover, call to action, subject line suggestion.""",
            agent=analyst,
            expected_output="Structured email brief: purpose, key points, CTA, and suggested subject line",
        )

        # Task 2: Write email
        write_task = create_task(
            description="""Using the analysis, draft a complete professional email.
Tone: {tone}. Recipient: {recipient}.
Include: Subject line, greeting, body paragraphs, closing, signature placeholder.
Keep it concise — under 200 words for the body.""",
            agent=writer,
            expected_output="Complete formatted email ready to send",
            context=[analyze_task],
        )

        crew = Crew(
            agents=[analyst, writer],
            tasks=[analyze_task, write_task],
            process=Process.sequential,
            verbose=self.config.crewai_verbose,
        )

        return crew

    def map_input_to_kickoff(self, input: AgentInput) -> dict[str, Any]:
        context = input.query  # The main context/purpose
        tone = input.context.get("tone", "professional and friendly")
        recipient = input.context.get("recipient", "a potential client")

        # Apply tone preset if specified
        if tone in self.TONE_PRESETS:
            tone = self.TONE_PRESETS[tone]

        return {
            "context": context,
            "tone": tone,
            "recipient": recipient,
        }

    def map_result_to_output(self, result: Any) -> AgentOutput:
        email_text = str(result) if result else ""
        return AgentOutput(
            result=email_text,
            success=bool(email_text),
            metadata={"tone": "professional", "format": "email"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_email_drafting_cli():
    """Create CLI with email-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="email-drafting-agent",
        help="Email Drafting Agent - A two-agent crew that drafts professional emails",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = EmailDraftingAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        context: str = typer.Option(
            "Follow up on our product demo from last Tuesday. They seemed interested but haven't responded.",
            "--context",
            "-c",
            help="Email context/purpose",
        ),
        tone: str = typer.Option(
            "professional and friendly",
            "--tone",
            "-t",
            help="Email tone (or preset: professional, friendly, concise, persuasive, apologetic, follow-up)",
        ),
        recipient: str = typer.Option(
            "a potential client",
            "--recipient",
            "-r",
            help="Who the email is for",
        ),
        model: str = typer.Option(config.default_model, "--model", "-m", help="LLM model"),
        temperature: float = typer.Option(config.temperature, "--temperature", help="Temperature"),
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
        agent = EmailDraftingAgent(config=cfg)

        input = AgentInput(
            query=context,
            context={"tone": tone, "recipient": recipient},
        )

        console.print(f"[bold cyan]Drafting email...[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]DRAFTED EMAIL[/bold green]")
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

    @app.command("tones")
    def list_tones():
        """List available tone presets."""
        from rich.table import Table
        table = Table(title="Available Tone Presets")
        table.add_column("Preset", style="cyan")
        table.add_column("Description", style="white")
        for preset, desc in agent.TONE_PRESETS.items():
            table.add_row(preset, desc)
        console.print(table)

    return app


app = create_email_drafting_cli()


if __name__ == "__main__":
    app()