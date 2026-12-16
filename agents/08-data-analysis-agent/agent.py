"""
Data Analysis Agent using LangChain + pandas.

Loads a CSV/Excel file and answers analytical questions about it using
natural language. The agent generates Python/pandas code to answer questions.

Usage:
    python agent.py --file data.csv
    python agent.py --file sales.xlsx --question "What is the monthly revenue trend?"
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file data.csv --question "Top products"
"""

import argparse
import os
import pandas as pd
from typing import Any

from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain.agents import AgentExecutor

from agent_core.adapters import LangChainAgentAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)


def create_sample_data(path: str):
    """Creates a sample sales dataset for demo."""
    import random
    from datetime import date, timedelta

    random.seed(42)
    rows = []
    products = ["Laptop", "Phone", "Tablet", "Monitor", "Keyboard"]
    regions = ["North", "South", "East", "West"]
    start = date(2024, 1, 1)

    for i in range(200):
        d = start + timedelta(days=random.randint(0, 364))
        rows.append({
            "date": d.isoformat(),
            "product": random.choice(products),
            "region": random.choice(regions),
            "quantity": random.randint(1, 20),
            "unit_price": round(random.uniform(50, 2000), 2),
            "revenue": 0,
        })

    df = pd.DataFrame(rows)
    df["revenue"] = df["quantity"] * df["unit_price"]
    df.to_csv(path, index=False)
    return df


class DataAnalysisAgent(LangChainAgentAdapter):
    """Data Analysis Agent using LangChain pandas agent."""

    name = "Data Analysis Agent"
    description = "Loads CSV/Excel files and answers analytical questions using pandas"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None, file_path: str = "sample_data.csv"):
        super().__init__(config)
        self._file_path = file_path
        self._df: pd.DataFrame | None = None
        self._agent_executor: AgentExecutor | None = None

    def build_runnable(self) -> AgentExecutor:
        if self._agent_executor is not None:
            return self._agent_executor

        # Ensure data is loaded
        if self._df is None:
            self._load_data()

        llm = get_llm(self.config, temperature=0)

        self._agent_executor = create_pandas_dataframe_agent(
            llm,
            self._df,
            verbose=self.config.crewai_verbose,
            allow_dangerous_code=True,  # Required for pandas agent
            handle_parsing_errors=True,
        )

        logger.info(f"Loaded data: {len(self._df)} rows × {len(self._df.columns)} columns")
        logger.info(f"Columns: {', '.join(self._df.columns)}")

        return self._agent_executor

    def _load_data(self):
        """Load data from file or create sample."""
        if self._file_path == "sample_data.csv" and not os.path.exists("sample_data.csv"):
            logger.info("Creating sample sales dataset...")
            self._df = create_sample_data("sample_data.csv")
        else:
            ext = os.path.splitext(self._file_path)[1].lower()
            if ext in (".xlsx", ".xls"):
                self._df = pd.read_excel(self._file_path)
            else:
                self._df = pd.read_csv(self._file_path)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        return {"input": input.query}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        output_text = result.get("output", "") if isinstance(result, dict) else str(result)
        return AgentOutput(
            result=output_text,
            success=bool(output_text),
            metadata={
                "file_path": self._file_path,
                "rows": len(self._df) if self._df is not None else 0,
                "columns": list(self._df.columns) if self._df is not None else [],
            },
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_data_analysis_cli():
    """Create CLI with data analysis specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="data-analysis-agent",
        help="Data Analysis Agent - Loads CSV/Excel and answers analytical questions",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = DataAnalysisAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        file: str = typer.Option("sample_data.csv", "--file", help="CSV or Excel file to analyze"),
        question: str = typer.Option(None, "--question", "-q", help="Single question (omit for interactive)"),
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
        agent = DataAnalysisAgent(config=cfg, file_path=file)

        if question:
            # Single question mode
            input = AgentInput(query=question)
            output = agent.execute(input)

            if json_output:
                import json
                console.print(json.dumps(output.to_dict(), indent=2))
            else:
                if output.success:
                    console.print(f"\n[bold green]Answer:[/bold green] {output.result}")
                else:
                    console.print(f"[red]Error:[/red] {output.error}")
                    raise typer.Exit(1)
        else:
            # Interactive mode
            console.print(f"\n[bold cyan]Data Analysis Agent ready.[/bold cyan] Ask questions about your data. Type 'quit' to exit.\n")
            console.print(f"[dim]Loaded: {file}[/dim]")

            # Show example questions
            console.print("[dim]Example questions:[/dim]")
            console.print("  [dim]- What is the total revenue by product?[/dim]")
            console.print("  [dim]- Which region has the highest average order value?[/dim]")
            console.print("  [dim]- Show me the top 5 sales days[/dim]\n")

            while True:
                try:
                    user_input = console.input("[bold]You:[/bold] ").strip()
                except (EOFError, KeyboardInterrupt):
                    break

                if user_input.lower() in ("quit", "exit", "q"):
                    break
                if not user_input:
                    continue

                input = AgentInput(query=user_input)
                output = agent.execute(input)

                if output.success:
                    console.print(f"[bold green]Agent:[/bold green] {output.result}\n")
                else:
                    console.print(f"[red]Error:[/red] {output.error}\n")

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


app = create_data_analysis_cli()


if __name__ == "__main__":
    app()