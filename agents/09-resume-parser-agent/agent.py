"""
Resume Parser Agent using LangChain.

Extracts structured information from resume text or PDF:
contact info, skills, experience, education, and provides
a candidate summary and fit score for a job description.

Usage:
    python agent.py --resume resume.txt
    python agent.py --resume resume.pdf --job-desc "Senior Python Developer with 5+ years..."
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --resume resume.txt
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import pypdf
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda

from agent_core.adapters import LangChainAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)

PARSE_PROMPT = """Extract structured information from this resume and return JSON:
{
  "name": "full name",
  "email": "email or null",
  "phone": "phone or null",
  "location": "city, country or null",
  "linkedin": "URL or null",
  "github": "URL or null",
  "summary": "2-3 sentence professional summary",
  "years_experience": number,
  "current_title": "current/most recent job title",
  "skills": {
    "languages": ["Python", "JavaScript", ...],
    "frameworks": ["Django", "React", ...],
    "tools": ["Docker", "Git", ...],
    "soft_skills": ["leadership", ...]
  },
  "experience": [{"title": "...", "company": "...", "duration": "...", "highlights": ["..."]}],
  "education": [{"degree": "...", "institution": "...", "year": "..."}],
  "certifications": ["..."],
  "languages_spoken": ["English", ...]
}
Return only valid JSON."""

FIT_PROMPT = """Given this candidate profile and job description, return JSON:
{
  "fit_score": 0-100,
  "fit_label": "Excellent|Good|Fair|Poor",
  "strengths": ["matching point 1", "matching point 2", ...],
  "gaps": ["missing skill 1", ...],
  "recommendation": "Hire|Consider|Pass",
  "recommendation_reason": "2-3 sentence explanation"
}
Return only valid JSON."""


def parse_json_response(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def read_resume_text(path: str) -> str:
    """Read resume text from file (txt or pdf)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            import pypdf
            with open(path, "rb") as f:
                reader = pypdf.PdfReader(f)
                return "\n".join(page.extract_text() for page in reader.pages)
        except ImportError:
            logger.warning("pypdf not installed. Install with: pip install pypdf")
            raise
    with open(path) as f:
        return f.read()


SAMPLE_RESUME = """
Jane Doe
jane.doe@email.com | +1 (555) 123-4567 | San Francisco, CA
linkedin.com/in/janedoe | github.com/janedoe

SUMMARY
Senior Python developer with 7 years of experience building scalable web applications
and data pipelines. Led teams of 5-8 engineers at Series B startups.

EXPERIENCE
Senior Software Engineer | TechCorp Inc. | 2021-present
- Architected microservices platform handling 10M requests/day using FastAPI + Kubernetes
- Reduced API latency by 40% through Redis caching and async optimization
- Led migration from monolith to microservices (12-month project, 5 engineers)

Software Engineer | DataFlow Systems | 2018-2021
- Built ML data pipelines processing 500GB/day using Apache Spark and Airflow
- Developed REST APIs with Django REST Framework serving 50k daily users

SKILLS
Languages: Python, JavaScript, SQL, Bash
Frameworks: FastAPI, Django, React, Spark
Tools: Docker, Kubernetes, Redis, PostgreSQL, Git, Airflow
Cloud: AWS (EC2, S3, RDS, Lambda)

EDUCATION
B.S. Computer Science | UC Berkeley | 2017

CERTIFICATIONS
AWS Solutions Architect Associate
"""


class ResumeParserAgent(LangChainAdapter):
    """Resume Parser Agent using LangChain."""

    name = "Resume Parser Agent"
    description = "Extracts structured information from resume text/PDF and provides job fit analysis"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_runnable(self) -> Runnable:
        def parse_resume_runnable(inputs: dict[str, Any]) -> dict[str, Any]:
            resume_text = inputs["resume_text"]
            job_desc = inputs.get("job_desc")

            llm = get_llm(self.config, temperature=0)

            # Parse resume
            messages = [
                SystemMessage(content=PARSE_PROMPT),
                HumanMessage(content=resume_text),
            ]
            response = llm.invoke(messages)
            profile = parse_json_response(response.content)

            # Score fit if job description provided
            fit_result = None
            if job_desc:
                fit_messages = [
                    SystemMessage(content=FIT_PROMPT),
                    HumanMessage(content=f"Candidate profile:\n{json.dumps(profile, indent=2)}\n\nJob description:\n{job_desc}"),
                ]
                fit_response = llm.invoke(fit_messages)
                fit_result = parse_json_response(fit_response.content)

            return {"profile": profile, "fit": fit_result}

        return RunnableLambda(parse_resume_runnable)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        resume_text = input.query  # Could be file path or direct text
        job_desc = input.context.get("job_desc")

        # If it looks like a file path, read it
        if resume_text and (resume_text.endswith(".txt") or resume_text.endswith(".pdf")):
            if os.path.exists(resume_text):
                resume_text = read_resume_text(resume_text)
            else:
                logger.warning(f"File not found: {resume_text}, treating as direct text")

        return {"resume_text": resume_text, "job_desc": job_desc}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        profile = result.get("profile", {}) if isinstance(result, dict) else {}
        fit = result.get("fit", {}) if isinstance(result, dict) else {}

        # Format output
        output_lines = [
            f"Name: {profile.get('name')}",
            f"Title: {profile.get('current_title')}",
            f"Experience: {profile.get('years_experience')} years",
            f"Skills: {', '.join(profile.get('skills', {}).get('languages', []))}",
            f"\nSummary: {profile.get('summary')}",
        ]

        if fit:
            fit_label = fit.get("fit_label", "N/A")
            label_emoji = {"Excellent": "🟢", "Good": "🟡", "Fair": "🟠", "Poor": "🔴"}.get(fit_label, "⚪")
            output_lines.extend([
                "",
                "=" * 60,
                "JOB FIT ANALYSIS",
                "=" * 60,
                f"{label_emoji} Fit Score: {fit.get('fit_score', 'N/A')}/100 ({fit_label})",
                f"✅ Strengths: {', '.join(fit.get('strengths', [])[:3])}",
                f"⚠️  Gaps: {', '.join(fit.get('gaps', ['None identified'])[:3])}",
                f"🎯 Recommendation: {fit.get('recommendation', 'N/A')}",
                f"💭 {fit.get('recommendation_reason', 'N/A')}",
            ])

        output_text = "\n".join(output_lines)
        return AgentOutput(
            result=output_text,
            success=bool(output_text),
            metadata={"profile": profile, "fit": fit},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_resume_parser_cli():
    """Create CLI with resume-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="resume-parser-agent",
        help="Resume Parser Agent - Extracts structured info from resume and provides job fit analysis",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = ResumeParserAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        resume: str = typer.Option(None, "--resume", help="Path to resume file (.txt or .pdf)"),
        job_desc: str = typer.Option(None, "--job-desc", help="Job description to match against"),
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
        agent = ResumeParserAgent(config=cfg)

        # Use sample resume if none provided
        if not resume:
            console.print("[dim]Using sample resume (pass --resume to use your own)[/dim]")
            resume = SAMPLE_RESUME

        input = AgentInput(query=resume, context={"job_desc": job_desc})

        console.print(f"[bold cyan]Parsing resume...[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]PARSED RESUME[/bold green]")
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


app = create_resume_parser_cli()


if __name__ == "__main__":
    app()