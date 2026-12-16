"""
SQL Query Agent using LangChain.

Connects to a SQLite database and answers natural language questions
by generating and executing SQL queries.

Usage:
    python agent.py                          # uses demo database
    python agent.py --db path/to/db.sqlite   # your database
    python agent.py --db mydb.sqlite --question "How many users signed up last month?"
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --db data.sqlite --question "Total sales by category"
"""

import argparse
import os
import sqlite3
from pathlib import Path
from urllib.parse import quote

from langchain_community.utilities import SQLDatabase
from langchain.agents import create_sql_agent, AgentExecutor
from langchain.agents.agent_toolkits import SQLDatabaseToolkit
from langchain.agents.agent_types import AgentType

from agent_core.adapters import LangChainAgentAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)


def create_demo_database(db_path: str):
    """Creates a demo e-commerce SQLite database for testing."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT UNIQUE,
            country TEXT,
            created_at DATE DEFAULT CURRENT_DATE
        );
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT,
            price REAL NOT NULL,
            stock INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER REFERENCES customers(id),
            product_id INTEGER REFERENCES products(id),
            quantity INTEGER NOT NULL,
            total REAL NOT NULL,
            order_date DATE DEFAULT CURRENT_DATE
        );
        INSERT OR IGNORE INTO customers VALUES
            (1,'Alice Johnson','alice@example.com','USA','2024-01-15'),
            (2,'Bob Smith','bob@example.com','UK','2024-02-20'),
            (3,'Carlos Lima','carlos@example.com','Brazil','2024-03-10'),
            (4,'Diana Prince','diana@example.com','USA','2024-01-05');
        INSERT OR IGNORE INTO products VALUES
            (1,'Laptop Pro','Electronics',1299.99,45),
            (2,'Wireless Mouse','Electronics',29.99,200),
            (3,'Python Book','Books',49.99,120),
            (4,'Standing Desk','Furniture',599.99,15);
        INSERT OR IGNORE INTO orders VALUES
            (1,1,1,1,1299.99,'2024-04-01'),
            (2,1,2,2,59.98,'2024-04-01'),
            (3,2,3,1,49.99,'2024-04-05'),
            (4,3,4,1,599.99,'2024-04-10'),
            (5,4,1,1,1299.99,'2024-04-12'),
            (6,2,2,3,89.97,'2024-04-15');
    """)
    conn.commit()
    conn.close()


def sqlite_uri(db_path: str, read_only: bool = True) -> str:
    abs_path = os.path.abspath(db_path)
    if read_only:
        return f"sqlite:///file:{quote(abs_path)}?mode=ro&uri=true"
    return f"sqlite:///{abs_path}"


class SQLQueryAgent(LangChainAgentAdapter):
    """SQL Query Agent using LangChain."""

    name = "SQL Query Agent"
    description = "Connects to SQLite database and answers natural language questions by generating and executing SQL queries"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None, db_path: str = "demo.sqlite", read_only: bool = True):
        super().__init__(config)
        self._db_path = db_path
        self._read_only = read_only
        self._db: SQLDatabase | None = None
        self._agent_executor: AgentExecutor | None = None

    def build_runnable(self) -> AgentExecutor:
        if self._agent_executor is not None:
            return self._agent_executor

        # Ensure demo database exists
        if self._db_path == "demo.sqlite" and not os.path.exists("demo.sqlite"):
            logger.info("Creating demo e-commerce database...")
            create_demo_database("demo.sqlite")

        self._db = SQLDatabase.from_uri(sqlite_uri(self._db_path, read_only=self._read_only))
        llm = get_llm(self.config, temperature=0)
        toolkit = SQLDatabaseToolkit(db=self._db, llm=llm)

        self._agent_executor = create_sql_agent(
            llm=llm,
            toolkit=toolkit,
            agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=self.config.crewai_verbose,
            handle_parsing_errors=True,
        )

        logger.info(f"Connected to: {self._db_path} ({'read-write' if not self._read_only else 'read-only'})")
        logger.info(f"Tables: {', '.join(self._db.get_table_names())}")

        return self._agent_executor

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        return {"input": input.query}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        output_text = result.get("output", "") if isinstance(result, dict) else str(result)
        return AgentOutput(
            result=output_text,
            success=bool(output_text),
            metadata={
                "db_path": self._db_path,
                "read_only": self._read_only,
                "tables": self._db.get_table_names() if self._db else [],
            },
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_sql_query_cli():
    """Create CLI with SQL-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="sql-query-agent",
        help="SQL Query Agent - Answers natural language questions by generating and executing SQL queries",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        db: str = typer.Option("demo.sqlite", "--db", help="SQLite database path"),
        question: str = typer.Option(None, "--question", "-q", help="Natural language question (omit for interactive)"),
        allow_write: bool = typer.Option(False, "--allow-write", help="Open database read-write instead of read-only"),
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

        # Create agent
        agent = SQLQueryAgent(config=cfg, db_path=db, read_only=not allow_write)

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
            console.print(f"\n[bold cyan]SQL Agent ready.[/bold cyan] Ask questions in natural language. Type 'quit' to exit.\n")
            console.print(f"[dim]Connected to: {db} ({'read-write' if not allow_write else 'read-only'})[/dim]")

            # Show tables
            try:
                agent.build_runnable()  # Initialize to get tables
                if agent._db:
                    console.print(f"[dim]Tables: {', '.join(agent._db.get_table_names())}[/dim]")
            except Exception as e:
                console.print(f"[yellow]Warning: Could not list tables: {e}[/dim]")

            console.print()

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
        agent = SQLQueryAgent()
        table = Table(title=f"{agent.name} v{agent.version}")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="white")
        table.add_row("Name", agent.name)
        table.add_row("Description", agent.description)
        table.add_row("Version", agent.version)
        table.add_row("Framework", agent.framework)
        table.add_row("Default Model", config.default_model)
        console.print(table)

    @app.command("tables")
    def show_tables(
        db: str = typer.Option("demo.sqlite", "--db", help="SQLite database path"),
        allow_write: bool = typer.Option(False, "--allow-write", help="Open database read-write"),
    ):
        """Show database tables."""
        agent = SQLQueryAgent(config=config, db_path=db, read_only=not allow_write)
        agent.build_runnable()
        if agent._db:
            console.print(f"[bold]Tables in {db}:[/bold]")
            for table in agent._db.get_table_names():
                console.print(f"  • {table}")
        else:
            console.print("[red]Could not connect to database[/red]")

    return app


app = create_sql_query_cli()


if __name__ == "__main__":
    app()