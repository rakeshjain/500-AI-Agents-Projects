"""
Meeting Notes Agent.

Converts meeting transcript text into structured meeting notes:
summary, action items, decisions, and follow-ups.

Usage:
    python agent.py --transcript meeting.txt
    python agent.py --text "John: Let's ship v2 next Friday..."
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --transcript meeting.txt
"""

import json
import re
from datetime import date, datetime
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

NOTES_PROMPT = """You are a professional meeting note-taker. Convert the meeting transcript into structured notes as JSON:
{
  "meeting_title": "inferred title",
  "date": "today or mentioned date",
  "participants": ["name1", "name2"],
  "duration_estimate": "X minutes",
  "summary": "2-3 sentence executive summary",
  "key_decisions": ["decision 1", "decision 2"],
  "action_items": [
    {"task": "description", "owner": "person name or TBD", "due": "date or timeframe or TBD"}
  ],
  "discussion_topics": ["topic 1", "topic 2"],
  "blockers": ["blocker 1 or none"],
  "next_meeting": "scheduled time or TBD",
  "follow_up_questions": ["question needing resolution"]
}
Return only valid JSON."""

SAMPLE_TRANSCRIPT = """
Sarah: Alright everyone, let's get started. It's Monday the 3rd and we have John, Mike, and Lisa here.

John: Thanks Sarah. So the main thing I wanted to cover is the Q4 product roadmap.
We need to decide on the feature freeze date.

Sarah: I think we should freeze by November 15th. That gives QA three weeks before the holiday release.

Mike: That works for me. But we still need to finalize the payment integration. Lisa, where are you on that?

Lisa: I'm about 60% done. I need the API docs from the payment provider. I've emailed them twice but haven't heard back.

John: I'll escalate that today. I'll reach out to our account manager at PaymentCo. That's blocking us.

Sarah: Okay, so John will handle the PaymentCo escalation by end of today. Lisa continues on payment integration, targeting completion by November 10th.

Mike: I can help with testing once Lisa has a draft ready. Let's say I start testing November 11th.

Sarah: Great. Also, we decided to cut the social login feature from this release. Too risky to add now.

John: Agreed. We'll put it in Q1 backlog.

Sarah: Any other blockers? No? Okay. Same time next week, November 10th.
"""


def parse_json_response(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def format_notes(notes: dict) -> str:
    lines = [
        f"# {notes.get('meeting_title', 'Meeting Notes')}",
        f"**Date:** {notes.get('date', date.today().isoformat())}  |  **Duration:** {notes.get('duration_estimate', 'N/A')}",
        f"**Participants:** {', '.join(notes.get('participants', []))}",
        "",
        "## Summary",
        notes.get("summary", ""),
        "",
        "## Key Decisions",
    ]
    lines.extend([f"- {d}" for d in notes.get("key_decisions", [])])

    lines.extend(["", "## Action Items"])
    for item in notes.get("action_items", []):
        lines.append(f"- [ ] **{item.get('task', 'Task')}** — Owner: {item.get('owner', 'TBD')} | Due: {item.get('due', 'TBD')}")

    if notes.get("blockers"):
        lines.extend(["", "## Blockers"])
        lines.extend([f"- {b}" for b in notes["blockers"]])

    if notes.get("next_meeting") and notes["next_meeting"] != "TBD":
        lines.extend(["", f"**Next Meeting:** {notes['next_meeting']}"])

    return "\n".join(lines)


class MeetingNotesAgent(LangChainAdapter):
    """Meeting Notes Agent using LangChain."""

    name = "Meeting Notes Agent"
    description = "Converts meeting transcript text into structured meeting notes with summary, action items, decisions"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_runnable(self) -> Runnable:
        def generate_notes(inputs: dict[str, Any]) -> dict[str, Any]:
            transcript = inputs["transcript"]

            llm = get_llm(self.config, temperature=0)

            messages = [
                SystemMessage(content=NOTES_PROMPT),
                HumanMessage(content=f"Meeting transcript:\n\n{transcript}"),
            ]
            response = llm.invoke(messages)
            return parse_json_response(response.content)

        return RunnableLambda(generate_notes)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        transcript = input.query

        # If it looks like a file path, read it
        if transcript and (transcript.endswith(".txt") or transcript.endswith(".md")):
            transcript_path = Path(transcript)
            if transcript_path.exists():
                with transcript_path.open() as f:
                    transcript = f.read()
            else:
                logger.warning(f"File not found: {transcript}, treating as direct text")

        return {"transcript": transcript}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        notes = result if isinstance(result, dict) else {}

        # Format output as markdown
        formatted = format_notes(notes)

        return AgentOutput(
            result=formatted,
            success=bool(formatted),
            metadata={
                "meeting_title": notes.get("meeting_title"),
                "participants": notes.get("participants", []),
                "action_items_count": len(notes.get("action_items", [])),
            },
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_meeting_notes_cli():
    """Create CLI with meeting notes specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="meeting-notes-agent",
        help="Meeting Notes Agent - Converts meeting transcript into structured notes",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = MeetingNotesAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        transcript: str = typer.Option(None, "--transcript", help="Path to transcript text file"),
        text: str = typer.Option(None, "--text", help="Transcript text directly"),
        output: str = typer.Option("meeting_notes.md", "--output", "-o", help="Markdown output path"),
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
        agent = MeetingNotesAgent(config=cfg)

        # Use sample transcript if none provided
        if not transcript and not text:
            console.print("[dim]Using sample meeting transcript[/dim]")
            transcript = SAMPLE_TRANSCRIPT
        elif text:
            transcript = text

        input = AgentInput(query=transcript)

        console.print("[bold cyan]Processing meeting transcript...[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print("\n[bold green]MEETING NOTES[/bold green]")
                console.print("=" * 60)
                console.print(output.result)
                console.print("=" * 60)

                # Save to file
                if output:
                    output_path = Path(output)
                    if output_path.exists() and output == "meeting_notes.md":
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        output = f"meeting_notes_{stamp}.md"
                    with Path(output).open("w") as f:
                        f.write(output.result)
                    console.print(f"\n[dim]Saved to: {output}[/dim]")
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


app = create_meeting_notes_cli()


if __name__ == "__main__":
    app()
