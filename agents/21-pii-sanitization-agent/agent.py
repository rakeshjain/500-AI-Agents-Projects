"""
PII Sanitization Agent — client for the TrustBoost API.

Removes sensitive data (emails, phones, national IDs, bank accounts,
API keys) from text before it reaches an LLM or external API. Built for
autonomous agent pipelines where human review is not possible.

This is a thin client: the sanitization logic, models, and on-chain
proof live behind the TrustBoost API. The agent demonstrates the
privacy/security pattern — call it on any user text before an LLM call.

Usage:
    python agent.py --text "Call me at 555-123-4567, email a@b.com"
    python agent.py --file input.txt
    python agent.py   # runs the built-in demo

Uses the free trial (50 sanitizations) when no API key / tx_hash is set.
"""

import argparse
import os
import json
import requests
from typing import Any

from agent_core.adapters import LangChainAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)

API_BASE = os.environ.get("TRUSTBOOST_API_BASE", "https://api.trustboost.dev")
ENDPOINT = f"{API_BASE}/sanitize"

SUPPORTED_CONTEXTS = ["general", "financial", "legal", "medical", "code"]


def sanitize(text: str, context: str = "general", tx_hash: str = "TRIAL") -> dict:
    """Send text to TrustBoost and return the sanitized result.

    Args:
        text: raw text that may contain PII
        context: general | financial | legal | medical | code
        tx_hash: "TRIAL" for the free tier, or a Solana tx hash after payment
    """
    payload = {
        "text": text,
        "tx_hash": tx_hash,
        "wallet_address": os.environ.get("TRUSTBOOST_WALLET", "demo-agent"),
        "context": context,
    }
    try:
        resp = requests.post(ENDPOINT, json=payload, timeout=30)
    except requests.RequestException as e:
        # Fail closed: do NOT return raw PII on transport error.
        logger.error(f"Transport error: {e}")
        return {
            "status": "error",
            "risk_category": "CRITICAL",
            "sanitized_content": "[REDACTED — sanitization service unreachable]",
            "error": str(e),
        }

    if resp.status_code == 200:
        return resp.json()

    if resp.status_code == 402:
        # Payment required — the service is live but needs a paid tx_hash.
        return {
            "status": "payment_required",
            "risk_category": "CRITICAL",
            "sanitized_content": "[REDACTED — payment required to sanitize]",
            "detail": resp.json().get("error", "Payment required"),
        }

    # Any other failure: fail closed.
    logger.error(f"Sanitization failed: {resp.status_code} - {resp.text}")
    return {
        "status": "error",
        "risk_category": "CRITICAL",
        "sanitized_content": "[REDACTED — unexpected response]",
        "http_status": resp.status_code,
    }


DEMO_TEXT = (
    "Hi, I'm Juan Pérez. My email is juan.perez@example.com and my phone is "
    "+1-555-123-4567. RFC: PEMJ880126MNEZSN01. Account 0123456789. "
    "API key sk-abc123fakekeynotreal0000000000."
)


class PIISanitizationAgent(LangChainAdapter):
    """PII Sanitization Agent — client for the TrustBoost API."""

    name = "PII Sanitization Agent"
    description = "Removes sensitive data (emails, phones, national IDs, bank accounts, API keys) from text"
    version = "1.0.0"
    framework = "custom"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_runnable(self) -> None:
        # This agent uses direct API calls, not LangChain runnables
        pass

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        return {
            "text": input.query,
            "context": input.context.get("context", "general"),
            "tx_hash": input.context.get("tx_hash", "TRIAL"),
        }

    def map_result_to_output(self, result: Any) -> AgentOutput:
        if isinstance(result, dict):
            content = json.dumps(result, indent=2, ensure_ascii=False)
        else:
            content = str(result)

        return AgentOutput(
            result=content,
            success=result.get("status") == "success" if isinstance(result, dict) else bool(content),
            metadata={"type": "pii-sanitization"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_pii_sanitization_cli():
    """Create CLI with PII sanitization specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="pii-sanitization-agent",
        help="PII Sanitization Agent — Removes sensitive data from text using TrustBoost API",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = PIISanitizationAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        text: str = typer.Option(None, "--text", help="text to sanitize"),
        file: str = typer.Option(None, "--file", help="path to a text file to sanitize"),
        context: str = typer.Option("general", "--context", help="general|financial|legal|medical|code"),
        tx_hash: str = typer.Option("TRIAL", "--tx-hash", help="TRIAL for free tier, or Solana tx hash"),
        model: str = typer.Option(config.default_model, "--model", "-m", help="LLM model (not used for API call)"),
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
        agent = PIISanitizationAgent(config=cfg)

        # Get input text
        if args.file:
            with open(args.file, "r", encoding="utf-8") as f:
                text = f.read()
        elif args.text:
            text = args.text
        else:
            text = DEMO_TEXT
            console.print("[dim]No --text/--file provided. Running built-in demo.[/dim]\n")

        console.print(f"INPUT : {text[:120] + ('...' if len(text) > 120 else '')}")

        # Validate context
        if context not in SUPPORTED_CONTEXTS:
            console.print(f"[red]Invalid context: {context}. Supported: {', '.join(SUPPORTED_CONTEXTS)}[/red]")
            raise typer.Exit(1)

        # Call sanitization
        result = sanitize(text, context=context, tx_hash=tx_hash)

        if json_output:
            console.print(json.dumps(result, indent=2, ensure_ascii=False)[:800])
        else:
            status = result.get("status", "unknown")
            risk = result.get("risk_category", "UNKNOWN")
            sanitized = result.get("sanitized_content", "N/A")

            console.print(f"\nRESULT:")
            console.print(f"  Status: {status}")
            console.print(f"  Risk: {risk}")
            console.print(f"  Sanitized: {sanitized}")

            if "error" in result:
                console.print(f"  Error: {result['error']}")
            if "detail" in result:
                console.print(f"  Detail: {result['detail']}")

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

    @app.command("contexts")
    def list_contexts():
        """List supported contexts."""
        from rich.table import Table
        table = Table(title="Supported Contexts")
        table.add_column("Context", style="cyan")
        table.add_column("Description", style="white")
        for ctx, desc in {
            "general": "General purpose PII sanitization",
            "financial": "Financial documents, transactions",
            "legal": "Legal documents, contracts",
            "medical": "Medical records, HIPAA data",
            "code": "Source code, API keys, secrets",
        }.items():
            table.add_row(ctx, desc)
        console.print(table)

    return app


# For backward compatibility with argparse
def _argparse_main():
    """Legacy argparse entry point."""
    import sys
    parser = argparse.ArgumentParser(description="PII Sanitization Agent (TrustBoost client)")
    parser.add_argument("--text", help="text to sanitize")
    parser.add_argument("--file", help="path to a text file to sanitize")
    parser.add_argument("--context", default="general", help="general|financial|legal|medical|code")
    parser.add_argument("--tx-hash", default="TRIAL", help="TRIAL for free tier, or Solana tx hash")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        text = DEMO_TEXT
        print("No --text/--file provided. Running built-in demo.\n")

    print("INPUT :", text[:120] + ("..." if len(text) > 120 else ""))
    result = sanitize(text, context=args.context, tx_hash=args.tx_hash)
    print("\nRESULT :")
    print(json.dumps(result, indent=2, ensure_ascii=False)[:800])


if __name__ == "__main__":
    import sys
    if "--" in sys.argv[1:2] or len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        # Use typer CLI
        import typer
        app = create_pii_sanitization_cli()
        app()
    else:
        # Use legacy argparse
        _argparse_main()