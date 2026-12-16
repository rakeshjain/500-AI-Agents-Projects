"""
GitHub Issue Triager using LangGraph.

Analyzes a GitHub issue and produces: severity label, category,
reproduction steps summary, and suggested assignee type.

Usage:
    python agent.py --title "Login fails on mobile Safari" --body "When I try..."
    python agent.py --issue-url https://github.com/owner/repo/issues/123
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --title "Bug" --body "Details"
"""

import argparse
import json
import os
import re
import requests
from typing import Any, TypedDict
from typing_extensions import Annotated

from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, SystemMessage

from agent_core.adapters import LangGraphAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)

TRIAGE_PROMPT = """You are a GitHub issue triager. Analyze the issue and return a JSON object with:
{
  "severity": "critical|high|medium|low",
  "category": "bug|feature|documentation|question|performance|security",
  "priority_score": 1-10,
  "labels": ["list", "of", "suggested", "labels"],
  "summary": "one sentence summary",
  "reproduction_clear": true/false,
  "assignee_type": "frontend|backend|devops|documentation|security|any",
  "needs_more_info": true/false,
  "triage_notes": "2-3 sentences of triager notes"
}
Return only valid JSON, no markdown."""


def parse_json_response(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


class TriageState(TypedDict):
    messages: Annotated[list, add_messages]
    title: str
    body: str
    labels: list[str]
    triage_result: dict


class GitHubIssueTriager(LangGraphAdapter):
    """GitHub Issue Triager using LangGraph."""

    name = "GitHub Issue Triager"
    description = "Analyzes GitHub issues and produces severity, category, labels, and assignee recommendations"
    version = "1.0.0"
    framework = "langgraph"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._github_token = os.getenv("GITHUB_TOKEN")

    @property
    def state_schema(self) -> type:
        return TriageState

    def build_graph(self) -> StateGraph:
        graph = StateGraph(self.state_schema)

        def fetch_issue(state: TriageState) -> TriageState:
            """Fetch issue from GitHub if URL provided."""
            # This is handled in map_input_to_state for URL case
            # For direct title/body, just pass through
            return state

        def triage_issue(state: TriageState) -> TriageState:
            """Analyze issue and produce triage result."""
            llm = get_llm(self.config, temperature=0)

            issue_text = f"Title: {state['title']}\n\nBody:\n{state['body']}"
            if state.get("labels"):
                issue_text += f"\n\nExisting labels: {', '.join(state['labels'])}"

            messages = [
                SystemMessage(content=TRIAGE_PROMPT),
                HumanMessage(content=issue_text),
            ]

            response = llm.invoke(messages)
            triage_data = parse_json_response(response.content)
            logger.info(f"Triage complete: {triage_data.get('severity', 'unknown')}")
            return {"triage_result": triage_data}

        def format_output(state: TriageState) -> TriageState:
            """Format final output for display."""
            return state

        graph.add_node("triage", triage_issue)
        graph.add_node("format", format_output)
        graph.set_entry_point("triage")
        graph.add_edge("triage", "format")
        graph.add_edge("format", END)

        return graph.compile()

    def map_input_to_state(self, input: AgentInput) -> dict:
        # Handle both URL and direct input
        title = input.query  # Could be URL or title
        body = input.context.get("body", "")
        labels = input.context.get("labels", [])
        issue_url = input.context.get("issue_url")

        if issue_url:
            # Fetch from GitHub API
            title, body, labels = self._fetch_github_issue(issue_url)

        return {
            "messages": [],
            "title": title,
            "body": body,
            "labels": labels,
            "triage_result": {},
        }

    def _fetch_github_issue(self, url: str) -> tuple[str, str, list]:
        """Fetch issue details from GitHub API."""
        match = re.match(r"https://github.com/([^/]+)/([^/]+)/issues/(\d+)", url)
        if not match:
            raise ValueError(f"Invalid GitHub issue URL: {url}")

        owner, repo, issue_num = match.groups()
        api_url = f"https://api.github.com/repos/{owner}/{repo}/issues/{issue_num}"
        headers = {}
        if self._github_token:
            headers["Authorization"] = f"token {self._github_token}"

        logger.info(f"Fetching issue from GitHub: {url}")
        r = requests.get(api_url, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
        return data["title"], data.get("body", ""), [l["name"] for l in data.get("labels", [])]

    def map_state_to_output(self, state: dict) -> AgentOutput:
        result = state.get("triage_result", {})

        if not result:
            return AgentOutput(result="", success=False, error="No triage result")

        # Format output for display
        severity = result.get("severity", "medium")
        severity_emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(severity, "⚪")

        output_text = (
            f"{severity_emoji} Severity: {severity.upper()} (Priority: {result.get('priority_score', 'N/A')}/10)\n"
            f"📁 Category: {result.get('category', 'N/A')}\n"
            f"👤 Assignee: {result.get('assignee_type', 'any')} team\n"
            f"🏷️  Labels: {', '.join(result.get('labels', []))}\n"
            f"📝 Summary: {result.get('summary', 'N/A')}\n"
            f"❓ Needs more info: {'Yes' if result.get('needs_more_info') else 'No'}\n"
            f"🔍 Reproduction clear: {'Yes' if result.get('reproduction_clear') else 'No'}\n"
            f"\n💭 Notes: {result.get('triage_notes', 'N/A')}"
        )

        return AgentOutput(
            result=output_text,
            success=True,
            metadata=result,
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_github_triager_cli():
    """Create CLI with GitHub-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="github-issue-triager",
        help="GitHub Issue Triager - Analyzes issues and produces severity, category, labels, and assignee recommendations",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = GitHubIssueTriager(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        title: str = typer.Option(None, "--title", help="Issue title (use with --body)"),
        body: str = typer.Option("", "--body", help="Issue body text"),
        issue_url: str = typer.Option(None, "--issue-url", help="GitHub issue URL"),
        labels: str = typer.Option("", "--labels", help="Comma-separated existing labels"),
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

        # Validate input
        if not issue_url and not title:
            console.print("[red]Either --issue-url or --title is required[/red]")
            raise typer.Exit(1)

        # Create fresh agent with updated config
        agent = GitHubIssueTriager(config=cfg)

        label_list = [l.strip() for l in labels.split(",")] if labels else []

        input = AgentInput(
            query=title if title else issue_url,
            context={
                "body": body,
                "labels": label_list,
                "issue_url": issue_url,
            },
        )

        console.print(f"[bold cyan]Triaging issue...[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]TRIAGE REPORT[/bold green]")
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

    return app


app = create_github_triager_cli()


if __name__ == "__main__":
    app()