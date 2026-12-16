"""
Customer Support Agent using LangGraph with RAG.

Handles customer queries using a knowledge base (product docs).
Routes complex issues to human escalation.

Usage:
    python agent.py
    python agent.py --kb-dir docs/          # load custom knowledge base
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022
"""

import argparse
import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from agent_core.adapters import LangGraphAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)

SAMPLE_KB = [
    "Product: CloudSync Pro. Features: real-time sync across 5 devices, 1TB storage, offline mode, version history 30 days.",
    "Pricing: Basic $9/mo (100GB, 2 devices), Pro $19/mo (1TB, 5 devices), Business $49/mo (5TB, unlimited devices).",
    "Cancellation: Cancel anytime from Account > Subscription > Cancel. Refunds available within 14 days of charge.",
    "Password reset: Go to login page, click 'Forgot Password', enter email. Reset link expires in 1 hour.",
    "Sync issues: Check internet connection, ensure app is updated, try Sign Out and Sign In. If persists, contact support.",
    "Supported platforms: Windows 10+, macOS 12+, iOS 15+, Android 10+, Linux (Beta).",
    "Data security: AES-256 encryption at rest and in transit. SOC 2 Type II certified. Zero-knowledge architecture.",
    "File size limit: Individual files up to 10GB (Pro/Business), 2GB (Basic). No limit on total number of files.",
]

ESCALATION_KEYWORDS = ["refund", "lawsuit", "furious", "fraud", "broken", "data loss", "cancel account", "charge", "billing error"]


class SupportState(TypedDict):
    messages: Annotated[list, add_messages]
    user_input: str
    retrieved_context: str
    response: str
    escalate: bool


class CustomerSupportAgent(LangGraphAdapter):
    """Customer Support Agent using LangGraph with RAG."""

    name = "Customer Support Agent"
    description = "Handles customer queries using a knowledge base (product docs) and routes complex issues to human escalation"
    version = "1.0.0"
    framework = "langgraph"

    def __init__(self, config: AgentConfig | None = None, kb_dir: str | None = None):
        super().__init__(config)
        self._kb_dir = kb_dir
        self._vectorstore = None

    @property
    def state_schema(self) -> type:
        return SupportState

    def build_graph(self) -> StateGraph:
        graph = StateGraph(self.state_schema)

        def retrieve_context(state: SupportState) -> SupportState:
            query = state["user_input"]
            if self._vectorstore is None:
                self._build_vectorstore()

            docs = self._vectorstore.similarity_search(query, k=3)
            context = "\n".join(d.page_content for d in docs)
            return {"retrieved_context": context}

        def check_escalation(state: SupportState) -> SupportState:
            text = state["user_input"].lower()
            needs_escalation = any(kw in text for kw in ESCALATION_KEYWORDS)
            return {"escalate": needs_escalation}

        def generate_response(state: SupportState) -> SupportState:
            llm = get_llm(self.config, temperature=0.2)
            conversation = state["messages"][:-1]  # exclude latest user msg

            if state.get("escalate"):
                response_text = "I understand your concern and I want to make sure this gets the attention it deserves. I'm connecting you with a senior support specialist who can resolve this directly. You'll hear back within 2 hours. Your case ID is #" + str(hash(state["user_input"]) % 100000) + "."
            else:
                messages = [
                    SystemMessage(content=f"""You are a helpful customer support agent for CloudSync Pro.
Use this knowledge base context to answer accurately:
{state['retrieved_context']}

Be friendly, concise, and solution-focused. If unsure, say so honestly."""),
                    *conversation,
                    HumanMessage(content=state["user_input"]),
                ]
                response = llm.invoke(messages)
                response_text = response.content

            return {"response": response_text, "messages": [AIMessage(content=response_text)]}

        def route_after_escalation_check(state: SupportState) -> Literal["generate", "generate"]:
            return "generate"

        graph.add_node("retrieve", retrieve_context)
        graph.add_node("check_escalation", check_escalation)
        graph.add_node("generate", generate_response)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "check_escalation")
        graph.add_edge("check_escalation", "generate")
        graph.add_edge("generate", END)

        return graph.compile()

    def _build_vectorstore(self):
        """Build FAISS vectorstore from knowledge base."""
        texts = self._load_kb_texts()
        splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
        docs_split = splitter.create_documents(texts)
        embeddings = OpenAIEmbeddings()
        self._vectorstore = FAISS.from_documents(docs_split, embeddings)
        logger.info(f"Built vectorstore with {len(docs_split)} chunks from {len(texts)} documents")

    def _load_kb_texts(self) -> list[str]:
        """Load knowledge base texts from directory or use sample."""
        if not self._kb_dir:
            return SAMPLE_KB

        root = Path(self._kb_dir)
        if not root.is_dir():
            raise ValueError(f"Knowledge base directory does not exist: {self._kb_dir}")

        texts = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
                texts.append(path.read_text(encoding="utf-8"))

        if not texts:
            raise ValueError(f"No .txt or .md files found in knowledge base directory: {self._kb_dir}")

        logger.info(f"Loaded {len(texts)} documents from {self._kb_dir}")
        return texts

    def map_input_to_state(self, input: AgentInput) -> dict:
        return {
            "messages": [],
            "user_input": input.query,
            "retrieved_context": "",
            "response": "",
            "escalate": False,
        }

    def map_state_to_output(self, state: dict) -> AgentOutput:
        response = state.get("response", "")
        escalate = state.get("escalate", False)

        output_text = response
        if escalate:
            output_text = f"[ESCALATED] {response}"

        return AgentOutput(
            result=output_text,
            success=bool(response),
            metadata={
                "escalated": escalate,
                "retrieved_chunks": len(state.get("retrieved_context", "").split("\n")),
            },
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_customer_support_cli():
    """Create CLI with customer support specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="customer-support-agent",
        help="Customer Support Agent - Handles queries using knowledge base with RAG and escalation",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = CustomerSupportAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        kb_dir: str = typer.Option(None, "--kb-dir", help="Directory containing .txt or .md support knowledge base files"),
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
        agent = CustomerSupportAgent(config=cfg, kb_dir=kb_dir)

        console.print(f"\n[bold cyan]Customer Support Agent (CloudSync Pro)[/bold cyan]")
        console.print("Type 'quit' to exit\n")

        state = {"messages": [], "user_input": "", "retrieved_context": "", "response": "", "escalate": False}

        while True:
            try:
                user_input = console.input("[bold]Customer:[/bold] ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if user_input.lower() in ("quit", "exit", "q"):
                break
            if not user_input:
                continue

            input = AgentInput(query=user_input)
            output = agent.execute(input)

            escalation_indicator = " [ESCALATED]" if output.metadata.get("escalated") else ""
            console.print(f"\n[bold green]Agent{escalation_indicator}:[/bold green] {output.result}\n")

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

    @app.command("escalation-keywords")
    def list_escalation_keywords():
        """List escalation trigger keywords."""
        from rich.table import Table
        table = Table(title="Escalation Keywords")
        table.add_column("Keyword", style="cyan")
        for kw in ESCALATION_KEYWORDS:
            table.add_row(kw)
        console.print(table)

    return app


SAMPLE_KB = [
    "Product: CloudSync Pro. Features: real-time sync across 5 devices, 1TB storage, offline mode, version history 30 days.",
    "Pricing: Basic $9/mo (100GB, 2 devices), Pro $19/mo (1TB, 5 devices), Business $49/mo (5TB, unlimited devices).",
    "Cancellation: Cancel anytime from Account > Subscription > Cancel. Refunds available within 14 days of charge.",
    "Password reset: Go to login page, click 'Forgot Password', enter email. Reset link expires in 1 hour.",
    "Sync issues: Check internet connection, ensure app is updated, try Sign Out and Sign In. If persists, contact support.",
    "Supported platforms: Windows 10+, macOS 12+, iOS 15+, Android 10+, Linux (Beta).",
    "Data security: AES-256 encryption at rest and in transit. SOC 2 Type II certified. Zero-knowledge architecture.",
    "File size limit: Individual files up to 10GB (Pro/Business), 2GB (Basic). No limit on total number of files.",
]

ESCALATION_KEYWORDS = ["refund", "lawsuit", "furious", "fraud", "broken", "data loss", "cancel account", "charge", "billing error"]


app = create_customer_support_cli()


if __name__ == "__main__":
    app()