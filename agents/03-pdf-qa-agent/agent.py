"""
PDF Q&A Agent using LlamaIndex.

Loads a PDF, indexes it, and answers questions about its content.
Maintains conversation history for follow-up questions.

Usage:
    python agent.py --pdf path/to/document.pdf
    python agent.py --pdf report.pdf --question "What is the main finding?"
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --pdf doc.pdf --question "Summarize"
"""

import argparse
from pathlib import Path
from typing import Any

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.chat_engine import BaseChatEngine

from agent_core.adapters import LlamaIndexAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)


class PDFQAAgent(LlamaIndexAdapter):
    """PDF Q&A Agent using LlamaIndex."""

    name = "PDF Q&A Agent"
    description = "Loads a PDF, indexes it, and answers questions about its content"
    version = "1.0.0"
    framework = "llamaindex"

    def __init__(self, config: AgentConfig | None = None, pdf_path: str | None = None):
        super().__init__(config)
        self._pdf_path = pdf_path
        self._query_engine: BaseQueryEngine | None = None
        self._chat_engine: BaseChatEngine | None = None

    def build_index(self) -> VectorStoreIndex:
        if not self._pdf_path:
            raise ValueError("PDF path is required. Use --pdf argument or set in context.")

        pdf_path = Path(self._pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self._pdf_path}")

        logger.info(f"Loading and indexing {self._pdf_path}...")

        # Configure LlamaIndex settings with shared LLM
        Settings.llm = get_llm(self.config, temperature=0)
        Settings.chunk_size = self.config.llamaindex_chunk_size
        Settings.chunk_overlap = self.config.llamaindex_chunk_overlap

        reader = SimpleDirectoryReader(input_files=[str(pdf_path)])
        docs = reader.load_data()
        index = VectorStoreIndex.from_documents(docs)

        logger.info(f"Indexed {len(docs)} document chunk(s)")
        return index

    def build_query_engine(self, index: VectorStoreIndex) -> BaseQueryEngine:
        return index.as_query_engine(similarity_top_k=5)

    def build_chat_engine(self, index: VectorStoreIndex) -> BaseChatEngine:
        memory = ChatMemoryBuffer.from_defaults(token_limit=4096)
        return index.as_chat_engine(chat_mode="context", memory=memory, verbose=False)

    def map_input_to_query(self, input: AgentInput) -> str:
        # Handle both --question flag and interactive mode
        return input.query

    def map_response_to_output(self, response: Any, input: AgentInput) -> AgentOutput:
        result = str(response.response) if hasattr(response, "response") else str(response)

        # Extract source citations
        sources = []
        if hasattr(response, "source_nodes"):
            for node in response.source_nodes:
                if hasattr(node, "metadata"):
                    meta = node.metadata
                    source = meta.get("file_path") or meta.get("source") or "Unknown"
                    if source not in sources:
                        sources.append(source)

        metadata = {"sources": sources} if sources else {}

        return AgentOutput(
            result=result,
            success=bool(result),
            metadata=metadata,
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_pdf_qa_cli():
    """Create CLI with PDF-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="pdf-qa-agent",
        help="PDF Q&A Agent - Loads a PDF and answers questions about its content",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        pdf: str = typer.Option(..., "--pdf", help="Path to PDF file"),
        question: str = typer.Option(None, "--question", "-q", help="Single question (omit for interactive mode)"),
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

        # Validate PDF path
        pdf_path = Path(pdf)
        if not pdf_path.exists():
            console.print(f"[red]PDF file not found: {pdf}[/red]")
            raise typer.Exit(1)

        # Create agent with PDF path
        agent = PDFQAAgent(config=cfg, pdf_path=str(pdf_path))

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
                    if output.metadata.get("sources"):
                        console.print(f"\n[dim]Sources: {', '.join(output.metadata['sources'])}[/dim]")
                else:
                    console.print(f"[red]Error:[/red] {output.error}")
                    raise typer.Exit(1)
        else:
            # Interactive mode
            console.print(f"\n[bold cyan]PDF Q&A Agent ready.[/bold cyan] Type 'quit' to exit.\n")
            console.print(f"[dim]Indexed: {pdf_path.name}[/dim]\n")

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
        agent = PDFQAAgent()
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


app = create_pdf_qa_cli()


if __name__ == "__main__":
    app()