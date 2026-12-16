"""
Code Review Agent using LangChain.

Reviews code for bugs, security issues, style violations, and
suggests improvements. Accepts a file path or inline code snippet.

Usage:
    python agent.py --file path/to/code.py
    python agent.py --code "def add(a,b): return a+b"
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file main.py
"""

import argparse
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from agent_core.adapters import LangChainAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an expert code reviewer. Analyze the provided code and return a structured review covering:

1. **Bugs & Correctness** — logic errors, edge cases, exception handling
2. **Security Issues** — injection risks, secrets exposure, unsafe operations
3. **Performance** — inefficiencies, unnecessary computation, memory issues
4. **Code Style** — PEP 8 violations, naming conventions, readability
5. **Improvements** — refactoring suggestions, better patterns

Format: Use markdown. Rate overall quality as: 🟢 Good / 🟡 Needs Work / 🔴 Critical Issues."""


class CodeReviewAgent(LangChainAdapter):
    """Code Review Agent using LangChain."""

    name = "Code Review Agent"
    description = "Reviews code for bugs, security issues, style violations, and suggests improvements"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._language = "python"

    def build_runnable(self) -> Runnable:
        llm = get_llm(self.config, temperature=0)

        def review_code(inputs: dict[str, Any]) -> dict[str, Any]:
            code = inputs["code"]
            language = inputs.get("language", "python")

            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Review this {language} code:\n\n```{language}\n{code}\n```"),
            ]

            response = llm.invoke(messages)
            return {"review": response.content}

        # Wrap as Runnable
        from langchain_core.runnables import RunnableLambda
        return RunnableLambda(review_code)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        # Extract code from query or context
        code = input.query
        language = input.context.get("language", "python")
        file_path = input.context.get("file_path")

        if file_path:
            path = Path(file_path)
            if path.exists():
                code = path.read_text()
                # Infer language from extension
                ext_map = {".py": "python", ".js": "javascript", ".ts": "typescript",
                          ".java": "java", ".go": "go", ".rs": "rust", ".cpp": "cpp",
                          ".c": "c", ".cs": "csharp", ".rb": "ruby", ".php": "php"}
                language = ext_map.get(path.suffix.lower(), language)

        return {"code": code, "language": language}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        review = result.get("review", "") if isinstance(result, dict) else str(result)
        return AgentOutput(
            result=review,
            success=bool(review),
            metadata={"language": self._language},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


# CLI with extra options for file/code input
def create_code_review_cli():
    """Create CLI with file/code specific options."""
    agent = CodeReviewAgent()

    # We need to override the default query behavior for mutually exclusive file/code
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="code-review-agent",
        help=agent.description,
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = agent.config

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        file: str = typer.Option(None, "--file", "-f", help="Path to file to review"),
        code: str = typer.Option(None, "--code", "-c", help="Inline code snippet to review"),
        language: str = typer.Option("python", "--language", "-l", help="Programming language"),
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

        # Require either file or code
        if file is None and code is None and ctx.invoked_subcommand is None:
            console.print("[red]Either --file or --code is required[/red]")
            console.print(ctx.get_help())
            raise typer.Exit(1)

        if file is not None:
            path = Path(file)
            if not path.exists():
                console.print(f"[red]File not found: {file}[/red]")
                raise typer.Exit(1)
            query = path.read_text()
            context = {"file_path": str(path), "language": language}
        else:
            query = code
            context = {"language": language}

        input = AgentInput(query=query, context=context)
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            from agent_core.cli import _display_output
            _display_output(output, verbose)

        if not output.success:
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


# Create CLI
app = create_code_review_cli()


if __name__ == "__main__":
    app()