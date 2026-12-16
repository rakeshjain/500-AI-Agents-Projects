"""
Unit Test Generator Agent.

Analyzes Python code and generates comprehensive pytest test suites
covering happy paths, edge cases, and error conditions.

Usage:
    python agent.py --file path/to/module.py
    python agent.py --code "def calculate_bmi(weight, height): return weight / height**2"
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file module.py
"""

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

TEST_PROMPT = """You are an expert Python test engineer. Generate a comprehensive pytest test suite for the provided code.

Requirements:
1. Use pytest fixtures where appropriate
2. Test happy paths (normal expected inputs)
3. Test edge cases (boundary values, empty inputs)
4. Test error conditions (invalid inputs, exceptions)
5. Use descriptive test names: `test_function_name_scenario`
6. Add brief docstrings to each test
7. Use `pytest.mark.parametrize` for repetitive tests
8. Mock external dependencies (API calls, file I/O, DB)
9. Aim for 90%+ code coverage

Output ONLY the complete test file content, ready to run with `pytest`."""


SAMPLE_CODE = '''
def calculate_discount(price: float, discount_percent: float) -> float:
    """Calculate discounted price."""
    if price < 0:
        raise ValueError("Price cannot be negative")
    if not 0 <= discount_percent <= 100:
        raise ValueError("Discount must be between 0 and 100")
    return price * (1 - discount_percent / 100)


def find_longest_word(text: str) -> str:
    """Find the longest word in a text string."""
    if not text or not text.strip():
        return ""
    words = text.split()
    return max(words, key=len)


class ShoppingCart:
    def __init__(self):
        self.items = {}

    def add_item(self, name: str, price: float, quantity: int = 1):
        if price < 0:
            raise ValueError("Price cannot be negative")
        if quantity < 1:
            raise ValueError("Quantity must be at least 1")
        if name in self.items:
            self.items[name]["quantity"] += quantity
        else:
            self.items[name] = {"price": price, "quantity": quantity}

    def remove_item(self, name: str):
        if name not in self.items:
            raise KeyError(f"Item '{name}' not in cart")
        del self.items[name]

    def total(self) -> float:
        return sum(item["price"] * item["quantity"] for item in self.items.values())
'''


class UnitTestGeneratorAgent(LangChainAdapter):
    """Unit Test Generator Agent using LangChain."""

    name = "Unit Test Generator Agent"
    description = "Analyzes Python code and generates comprehensive pytest test suites"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_runnable(self) -> Runnable:
        def generate_tests(inputs: dict[str, Any]) -> dict[str, Any]:
            code = inputs["code"]
            filename = inputs.get("filename", "module")

            llm = get_llm(self.config, temperature=0)

            messages = [
                SystemMessage(content=TEST_PROMPT),
                HumanMessage(content=f"Generate tests for this Python code (from `{filename}`):\n\n```python\n{code}\n```"),
            ]
            response = llm.invoke(messages)
            return {"tests": response.content}

        return RunnableLambda(generate_tests)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        code = input.query
        filename = input.context.get("filename", "module")

        # If it looks like a file path, read it
        if code and (code.endswith(".py") or code.endswith(".pyw")):
            code_path = Path(code)
            if code_path.exists():
                with code_path.open() as f:
                    code = f.read()
                filename = code_path.stem
            else:
                logger.warning(f"File not found: {code}, treating as direct code")

        return {"code": code, "filename": filename}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        tests = result.get("tests", "") if isinstance(result, dict) else str(result)

        # Clean up markdown fences if present
        if tests.startswith("```"):
            lines = tests.split("\n")
            tests = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

        return AgentOutput(
            result=tests,
            success=bool(tests),
            metadata={"type": "test-generation"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_unit_test_generator_cli():
    """Create CLI with test generator specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="unit-test-generator-agent",
        help="Unit Test Generator Agent - Analyzes Python code and generates comprehensive pytest test suites",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = UnitTestGeneratorAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        file: str = typer.Option(None, "--file", "-f", help="Python file to generate tests for"),
        code: str = typer.Option(None, "--code", "-c", help="Inline code to generate tests for"),
        output: str = typer.Option(None, "--output", "-o", help="Output file path (default: test_<name>.py)"),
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
        agent = UnitTestGeneratorAgent(config=cfg)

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
            module_name = file_path.stem
        else:
            code = code
            module_name = "module"

        input = AgentInput(
            query=code,
            context={"filename": module_name},
        )

        console.print(f"[bold cyan]Generating tests for: {module_name}[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                # Clean up markdown fences
                tests = output.result
                if tests.startswith("```"):
                    lines = tests.split("\n")
                    tests = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

                # Determine output file
                output_file = output or f"test_{module_name}.py"
                with Path(output_file).open("w") as f:
                    f.write(tests)

                console.print("\n[bold green]Tests generated![/bold green]")
                console.print(f"[dim]Saved to: {output_file}[/dim]")
                console.print(f"[dim]Run with: pytest {output_file} -v[/dim]")
                console.print("\n" + "=" * 60)
                console.print(tests[:500] + "..." if len(tests) > 500 else tests)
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


app = create_unit_test_generator_cli()


if __name__ == "__main__":
    app()
