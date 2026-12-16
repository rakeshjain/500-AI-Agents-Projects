"""
Documentation Writer Agent.

Generates comprehensive documentation for Python modules:
README, API reference, docstrings, and usage examples.

Usage:
    python agent.py --file path/to/module.py
    python agent.py --file src/utils.py --format readme
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file module.py
"""

import ast
from pathlib import Path
from typing import Any

from agent_core.adapters import LangChainAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda

logger = get_logger(__name__)


def extract_structure(code: str) -> str:
    """Extract functions, classes, and their signatures from Python code."""
    try:
        tree = ast.parse(code)
        structure = []

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                structure.append(f"{prefix} {node.name}({', '.join(args)})")
            elif isinstance(node, ast.ClassDef):
                structure.append(f"class {node.name}:")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        args = [a.arg for a in item.args.args]
                        prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                        structure.append(f"  {prefix} {item.name}({', '.join(args)})")

        return "\n".join(structure)
    except Exception as e:
        logger.warning(f"Could not parse structure: {e}")
        return "Could not parse structure"


README_PROMPT = """You are a technical documentation expert. Generate a complete, professional README.md for this Python module.

Include:
1. Module title and one-line description
2. Features list (bullet points)
3. Installation section
4. Quick Start with working code example
5. API Reference (each public function/class with parameters, return type, example)
6. Configuration (environment variables if any)
7. Error Handling section

Write in clear, developer-friendly markdown. Be specific and concrete."""


DOCSTRING_PROMPT = """Add comprehensive Google-style docstrings to every function and class that lacks them.

Format:
```
def function(param: type) -> return_type:
    \"\"\"One-line summary.

    Args:
        param: Description of parameter.

    Returns:
        Description of return value.

    Raises:
        ErrorType: When this error is raised.

    Example:
        >>> function(value)
        expected_output
    \"\"\"
```

Return the complete updated Python file with docstrings added."""


class DocumentationWriterAgent(LangChainAdapter):
    """Documentation Writer Agent using LangChain."""

    name = "Documentation Writer Agent"
    description = "Generates comprehensive documentation for Python modules: README, API reference, docstrings, and usage examples"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_runnable(self) -> Runnable:
        def generate_docs(inputs: dict[str, Any]) -> dict[str, Any]:
            code = inputs["code"]
            filename = inputs.get("filename", "module")
            format_type = inputs.get("format", "both")

            llm = get_llm(self.config, temperature=0)

            structure = extract_structure(code)

            results = {}

            if format_type in ("readme", "both"):
                readme_messages = [
                    SystemMessage(content=README_PROMPT),
                    HumanMessage(content=f"File: {filename}\n\nCode structure:\n{structure}\n\nFull code:\n```python\n{code[:3000]}\n```"),
                ]
                readme_response = llm.invoke(readme_messages)
                results["readme"] = readme_response.content

            if format_type in ("docstrings", "both"):
                docstring_messages = [
                    SystemMessage(content=DOCSTRING_PROMPT),
                    HumanMessage(content=f"Add docstrings to this Python file ({filename}):\n\n```python\n{code}\n```"),
                ]
                docstring_response = llm.invoke(docstring_messages)
                docstring_content = docstring_response.content
                # Clean markdown fences
                if "```python" in docstring_content:
                    docstring_content = docstring_content.split("```python")[1].split("```")[0].strip()
                results["docstrings"] = docstring_content

            return results

        return RunnableLambda(generate_docs)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        code = input.query
        filename = input.context.get("filename", "module")
        format_type = input.context.get("format", "both")

        # If it looks like a file path, read it
        if code and (code.endswith(".py") or code.endswith(".pyw")):
            code_path = Path(code)
            if code_path.exists():
                with code_path.open() as f:
                    code = f.read()
                filename = code_path.stem
            else:
                logger.warning(f"File not found: {code}, treating as direct code")

        return {"code": code, "filename": filename, "format": format_type}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        if isinstance(result, dict):
            parts = []
            if "readme" in result:
                parts.append(f"# README\n\n{result['readme']}")
            if "docstrings" in result:
                parts.append(f"# Documented Code\n\n```python\n{result['docstrings']}\n```")
            content = "\n\n---\n\n".join(parts)
        else:
            content = str(result)

        return AgentOutput(
            result=content,
            success=bool(content),
            metadata={"type": "documentation"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


README_PROMPT = """You are a technical documentation expert. Generate a complete, professional README.md for this Python module.

Include:
1. Module title and one-line description
2. Features list (bullet points)
3. Installation section
4. Quick Start with working code example
5. API Reference (each public function/class with parameters, return type, example)
6. Configuration (environment variables if any)
7. Error Handling section

Write in clear, developer-friendly markdown. Be specific and concrete."""


DOCSTRING_PROMPT = """Add comprehensive Google-style docstrings to every function and class that lacks them.

Format:
```
def function(param: type) -> return_type:
    \"\"\"One-line summary.

    Args:
        param: Description of parameter.

    Returns:
        Description of return value.

    Raises:
        ErrorType: When this error is raised.

    Example:
        >>> function(value)
        expected_output
    \"\"\"
```

Return the complete updated Python file with docstrings added."""


SAMPLE_CODE = r'''
import hashlib
import re
from datetime import datetime


def validate_email(email: str) -> bool:
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def hash_password(password: str, salt: str = "") -> str:
    combined = f"{password}{salt}"
    return hashlib.sha256(combined.encode()).hexdigest()


def parse_date(date_string: str) -> datetime:
    formats = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%Y%m%d"]
    for fmt in formats:
        try:
            return datetime.strptime(date_string, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unable to parse date: {date_string}")


class UserValidator:
    MIN_PASSWORD_LENGTH = 8

    def validate_username(self, username: str) -> tuple[bool, str]:
        if len(username) < 3:
            return False, "Username too short"
        if not re.match(r'^[a-zA-Z0-9_]+$', username):
            return False, "Only letters, numbers, underscores allowed"
        return True, ""

    def validate_password(self, password: str) -> tuple[bool, str]:
        if len(password) < self.MIN_PASSWORD_LENGTH:
            return False, f"Password must be at least {self.MIN_PASSWORD_LENGTH} characters"
        if not re.search(r'[A-Z]', password):
            return False, "Password must contain at least one uppercase letter"
        if not re.search(r'\d', password):
            return False, "Password must contain at least one digit"
        return True, ""
'''


def create_documentation_writer_cli():
    """Create CLI with documentation writer specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="documentation-writer-agent",
        help="Documentation Writer Agent - Generates comprehensive documentation for Python modules",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = DocumentationWriterAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        file: str = typer.Option(None, "--file", "-f", help="Python file to document"),
        code: str = typer.Option(None, "--code", "-c", help="Inline code to document"),
        format: str = typer.Option("both", "--format", help="Documentation format: readme, docstrings, both"),
        model: str = typer.Option(config.default_model, "--model", "-m", help="LLM model"),
        temperature: float = typer.Option(config.temperature, "--temperature", "-t", help="Temperature"),
        provider: str = typer.Option(config.provider.value, "--provider", "-p", help="LLM provider"),
        verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
        json_output: bool = typer.Option(False, "--json", "-j", help="JSON output"),
    ):
        from agent_core.config import LLMProvider, get_config

        cfg = get_config()
        cfg.default_model = model
        cfg.temperature = temperature
        try:
            cfg.provider = LLMProvider(provider.lower())
        except ValueError as err:
            console.print(f"[red]Invalid provider: {provider}[/red]")
            raise typer.Exit(1) from err

        if verbose:
            cfg.log_level = "DEBUG"

        from agent_core.logging import setup_logging
        setup_logging(cfg.log_level)

        # Create fresh agent with updated config
        agent = DocumentationWriterAgent(config=cfg)

        # Require either file or code
        if not file and not code and ctx.invoked_subcommand is None:
            console.print("[red]Either --file or --code is required[/red]")
            console.print(ctx.get_help())
            raise typer.Exit(1)

        if file:
            file_path = Path(file)
            if not file_path.exists():
                console.print(f"[red]File not found: {file}[/red]")
                raise typer.Exit(1)
            with file_path.open() as f:
                code = f.read()
            filename = file_path.name
        else:
            code = code
            filename = "module.py"

        input = AgentInput(
            query=code,
            context={"filename": filename, "format": format},
        )

        console.print(f"[bold cyan]Generating documentation for: {filename} (format: {format})[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print("\n[bold green]Documentation Generated![/bold green]")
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

    @app.command("formats")
    def list_formats():
        """List supported output formats."""
        from rich.table import Table
        table = Table(title="Supported Formats")
        table.add_column("Format", style="cyan")
        table.add_column("Description", style="white")
        for fmt, desc in {
            "readme": "Generate README.md with features, API reference, examples",
            "docstrings": "Add Google-style docstrings to Python code",
            "both": "Generate both README and docstrings",
        }.items():
            table.add_row(fmt, desc)
        console.print(table)

    return app


app = create_documentation_writer_cli()


if __name__ == "__main__":
    app()
