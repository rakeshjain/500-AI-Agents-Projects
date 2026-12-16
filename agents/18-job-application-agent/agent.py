"""
Job Application Agent using CrewAI.

Analyzes a job description and a candidate profile, then generates:
- Tailored cover letter
- Resume bullet points to highlight
- Interview preparation questions

Usage:
    python agent.py --job-desc "Senior Python Engineer at Stripe..." --candidate "7 years Python, FastAPI..."
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --job-desc "..." --candidate "..."
"""

import argparse
from typing import Any

from crewai import Agent as CrewAIAgent, Crew, Process, Task as CrewAITask

from agent_core.adapters import CrewAIAdapter, create_agent, create_task
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)

SAMPLE_JOB = """Senior Python Engineer at Stripe
We're looking for a Senior Python Engineer to join our API Platform team.

Requirements:
- 5+ years Python development
- Experience with distributed systems
- Strong understanding of REST APIs and microservices
- Experience with PostgreSQL, Redis
- Kubernetes experience preferred
- Strong communication skills

Responsibilities:
- Design and build high-performance APIs handling millions of requests/day
- Lead technical design reviews
- Mentor junior engineers
- Collaborate with product managers on technical feasibility
"""

SAMPLE_CANDIDATE = """
Jane Doe — 7 years Python experience
Current role: Senior Software Engineer at DataCorp
Skills: Python, FastAPI, Django, PostgreSQL, Redis, Docker, Kubernetes, AWS
Achievements:
- Built API platform handling 5M requests/day
- Led team of 4 engineers
- Reduced API latency by 40%
- Mentored 3 junior engineers
Education: BS Computer Science, UC Berkeley
"""


class JobApplicationAgent(CrewAIAdapter):
    """Job Application Agent using CrewAI."""

    name = "Job Application Agent"
    description = "Analyzes job description and candidate profile to generate tailored application materials"
    version = "1.0.0"
    framework = "crewai"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_crew(self) -> Crew:
        llm = get_llm(self.config, temperature=0.4)

        # Job Requirements Analyst
        analyst = create_agent(
            role="Job Requirements Analyst",
            goal="Analyze the job description and identify key requirements, values, and culture signals",
            backstory="Ex-hiring manager at FAANG with 10 years recruiting experience. Expert at decoding job descriptions.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Career Coach and Application Writer
        writer = create_agent(
            role="Career Coach and Application Writer",
            goal="Create tailored application materials that maximize interview chances",
            backstory="Career coach who has helped 500+ candidates land roles at top tech companies.",
            llm=llm,
            verbose=self.config.crewai_verbose,
        )

        # Analysis Task
        analyst_task = create_task(
            description="""Analyze this job description:
{job_desc}

Extract: top 5 required skills, culture signals, what this company values most, potential red flags, and key phrases to mirror in the application.""",
            agent=analyst,
            expected_output="Job analysis: key requirements, culture signals, important keywords",
        )

        # Application Task
        application_task = create_task(
            description="""Using the job analysis, create application materials for this candidate:
{candidate_profile}

Produce:
1. COVER LETTER (250-300 words, 3 paragraphs: hook, evidence, close)
2. TOP 5 RESUME BULLETS TO HIGHLIGHT (tailored to this specific role)
3. 10 LIKELY INTERVIEW QUESTIONS (5 behavioral, 5 technical) with suggested answer frameworks
4. NEGOTIATION RANGE ESTIMATE based on role seniority and company""",
            agent=writer,
            expected_output="Cover letter, resume bullets, interview questions, salary range",
            context=[analyst_task],
        )

        crew = Crew(
            agents=[analyst, writer],
            tasks=[analyst_task, application_task],
            process=Process.sequential,
            verbose=self.config.crewai_verbose,
        )

        return crew

    def map_input_to_kickoff(self, input: AgentInput) -> dict[str, Any]:
        return {
            "job_desc": input.query,
            "candidate_profile": input.context.get("candidate", ""),
        }

    def map_result_to_output(self, result: Any) -> AgentOutput:
        content = str(result) if result else ""
        return AgentOutput(
            result=content,
            success=bool(content),
            metadata={"type": "job-application"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_job_application_cli():
    """Create CLI with job application specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="job-application-agent",
        help="Job Application Agent - Generates tailored cover letter, resume bullets, interview prep",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = JobApplicationAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        job_desc: str = typer.Option(SAMPLE_JOB, "--job-desc", "-j", help="Job description text"),
        candidate: str = typer.Option(SAMPLE_CANDIDATE, "--candidate", "-c", help="Candidate profile summary"),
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
        agent = JobApplicationAgent(config=cfg)

        input = AgentInput(
            query=job_desc,
            context={"candidate": candidate},
        )

        console.print(f"[bold cyan]Preparing job application materials...[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]JOB APPLICATION PACKAGE[/bold green]")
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


app = create_job_application_cli()


if __name__ == "__main__":
    app()