"""
Standardized CLI for all agents.

Provides consistent command-line interface across all agents.
"""

from collections.abc import Callable
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent_core.base_agent import AgentInput, AgentOutput, BaseAgent
from agent_core.config import LLMProvider, get_config
from agent_core.logging import setup_logging

console = Console()


def standard_cli_options() -> dict[str, Any]:
    """Return standard CLI options as a dict for typer."""
    config = get_config()
    return {
        "model": typer.Option(
            config.default_model,
            "--model",
            "-m",
            help="LLM model to use",
            show_default=True,
        ),
        "temperature": typer.Option(
            config.temperature,
            "--temperature",
            "-t",
            help="Sampling temperature (0.0-2.0)",
            min=0.0,
            max=2.0,
            show_default=True,
        ),
        "provider": typer.Option(
            config.provider.value,
            "--provider",
            "-p",
            help="LLM provider",
            show_default=True,
        ),
        "verbose": typer.Option(
            False,
            "--verbose",
            "-v",
            help="Enable verbose output",
        ),
        "json_output": typer.Option(
            False,
            "--json",
            "-j",
            help="Output result as JSON",
        ),
        "config_file": typer.Option(
            None,
            "--config",
            "-c",
            help="Path to config file (YAML/JSON)",
        ),
    }


def create_cli(
    agent_class: type[BaseAgent],
    name: str | None = None,
    description: str | None = None,
    extra_options: dict[str, Any] | None = None,
    extra_commands: dict[str, Callable] | None = None,
) -> typer.Typer:
    """
    Create a standardized CLI for an agent.

    Args:
        agent_class: The agent class to instantiate
        name: CLI name (defaults to agent_class.name)
        description: CLI description (defaults to agent_class.description)
        extra_options: Additional CLI options specific to this agent
        extra_commands: Additional CLI commands specific to this agent

    Returns:
        Configured Typer app
    """
    # Instantiate agent to get metadata
    agent = agent_class()
    cli_name = name or agent.name.lower().replace(" ", "-")
    cli_description = description or agent.description

    app = typer.Typer(
        name=cli_name,
        help=cli_description,
        add_completion=False,
        rich_markup_mode="rich",
    )

    # Standard options
    options = standard_cli_options()
    if extra_options:
        options.update(extra_options)

    # Config instance shared across commands
    config = get_config()

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        query: str = typer.Argument(None, help="Query/input for the agent"),
        model: str = options["model"],
        temperature: float = options["temperature"],
        provider: str = options["provider"],
        verbose: bool = options["verbose"],
        json_output: bool = options["json_output"],
        config_file: str = options["config_file"],
    ):
        """Run the agent with the given query."""
        # Setup logging
        if verbose:
            config.log_level = "DEBUG"
        setup_logging(config.log_level)

        # Show help if no query and no subcommand
        if query is None and ctx.invoked_subcommand is None:
            console.print(Panel.fit(
                f"[bold]{agent.name}[/bold] v{agent.version}\n"
                f"{agent.description}\n\n"
                f"Framework: {getattr(agent, 'framework', 'unknown')}",
                title="Agent Info",
                border_style="blue",
            ))
            console.print(ctx.get_help())
            raise typer.Exit()

        if query is None:
            return

        # Update config with CLI overrides
        config.default_model = model
        config.temperature = temperature
        try:
            config.provider = LLMProvider(provider.lower())
        except ValueError as err:
            console.print(f"[red]Invalid provider: {provider}[/red]")
            raise typer.Exit(1) from err

        # Create input and execute
        input = AgentInput(query=query)

        console.print(f"[bold cyan]Running {agent.name}...[/bold cyan]")
        if verbose:
            console.print(f"Model: {model} | Temperature: {temperature} | Provider: {provider}")

        output = agent.execute(input)

        # Display output
        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            _display_output(output, verbose)

        if not output.success:
            raise typer.Exit(1)

    # Add extra commands
    if extra_commands:
        for cmd_name, cmd_func in extra_commands.items():
            app.command(name=cmd_name)(cmd_func)

    # Add info command
    @app.command("info")
    def info():
        """Show agent information."""
        table = Table(title=f"{agent.name} v{agent.version}")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="white")
        table.add_row("Name", agent.name)
        table.add_row("Description", agent.description)
        table.add_row("Version", agent.version)
        table.add_row("Framework", getattr(agent, "framework", "unknown"))
        table.add_row("Default Model", config.default_model)
        table.add_row("Default Temperature", str(config.temperature))
        table.add_row("Provider", config.provider.value)
        console.print(table)

    @app.command("config")
    def show_config():
        """Show current configuration."""
        table = Table(title="Configuration")
        table.add_column("Setting", style="cyan")
        table.add_column("Value", style="white")
        for field_name in config.model_fields:
            value = getattr(config, field_name)
            if "key" in field_name.lower() and value:
                value = "***"  # Redact secrets
            table.add_row(field_name, str(value))
        console.print(table)

    return app


def _display_output(output: AgentOutput, verbose: bool = False) -> None:
    """Display agent output in a nice format."""
    if output.success:
        console.print(Panel(
            output.result,
            title=f"[green]✓ Success[/green] ({output.latency_ms}ms)",
            border_style="green",
            expand=False,
        ))
    else:
        console.print(Panel(
            output.error or "Unknown error",
            title="[red]✗ Error[/red]",
            border_style="red",
            expand=False,
        ))

    if verbose and output.metadata:
        console.print("\n[bold]Metadata:[/bold]")
        for key, value in output.metadata.items():
            console.print(f"  {key}: {value}")

    if verbose and output.tokens_used:
        console.print(f"\n[dim]Tokens used: {output.tokens_used}[/dim]")
