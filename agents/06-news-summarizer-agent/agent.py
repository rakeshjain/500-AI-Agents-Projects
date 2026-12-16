"""
News Summarizer Agent using LangChain.

Fetches news articles and produces structured summaries with key insights.

Usage:
    python agent.py --topic "artificial intelligence"
    python agent.py --topic "climate change" --count 5
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --topic "AI"
"""

import argparse
import os
import requests
from typing import Any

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

SYSTEM_PROMPT = """You are a news analyst. Create a structured news briefing with:
1) Top Story
2) Key Themes (3 bullet points)
3) What to Watch
4) Quick Headlines list

Format: Use markdown. Be concise and actionable."""


class NewsSummarizerAgent(LangChainAdapter):
    """News Summarizer Agent using LangChain."""

    name = "News Summarizer Agent"
    description = "Fetches news articles and produces structured summaries with key insights"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._news_api_key = os.getenv("NEWS_API_KEY")

    def build_runnable(self) -> Runnable:
        def summarize_news(inputs: dict[str, Any]) -> dict[str, Any]:
            topic = inputs["topic"]
            articles = inputs["articles"]

            articles_text = "\n\n".join(
                f"Title: {a['title']}\nSource: {a.get('source', {}).get('name', 'Unknown')}\nSummary: {a.get('description', 'N/A')}"
                for a in articles[:5]
            )

            llm = get_llm(self.config, temperature=0)

            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Topic: {topic}\n\nArticles:\n{articles_text}"),
            ]

            response = llm.invoke(messages)
            return {"summary": response.content}

        return RunnableLambda(summarize_news)

    def fetch_news(self, topic: str, count: int = 5) -> list[dict]:
        """Fetch news articles from NewsAPI or return mock data."""
        if not self._news_api_key:
            logger.warning("NEWS_API_KEY not set, returning mock data")
            return [
                {"title": f"Major development in {topic}", "description": f"Researchers announce breakthrough in {topic} field.", "url": "https://example.com/1", "source": {"name": "Tech News"}},
                {"title": f"{topic.title()} industry sees rapid growth", "description": f"New report shows {topic} adoption up 40% year-over-year.", "url": "https://example.com/2", "source": {"name": "Business Daily"}},
                {"title": f"Experts weigh in on {topic} challenges", "description": f"Leading experts discuss obstacles facing the {topic} space.", "url": "https://example.com/3", "source": {"name": "Science Weekly"}},
            ]

        url = f"https://newsapi.org/v2/everything?q={topic}&language=en&pageSize={count}&sortBy=publishedAt&apiKey={self._news_api_key}"
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            return data.get("articles", [])
        except Exception as e:
            logger.error(f"Failed to fetch news: {e}")
            return []

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        topic = input.query
        count = input.context.get("count", 5)
        articles = self.fetch_news(topic, count)
        logger.info(f"Fetched {len(articles)} articles for topic: {topic}")
        return {"topic": topic, "articles": articles}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        summary = result.get("summary", "") if isinstance(result, dict) else str(result)
        return AgentOutput(
            result=summary,
            success=bool(summary),
            metadata={"topic": "news"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_news_summarizer_cli():
    """Create CLI with news-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="news-summarizer-agent",
        help="News Summarizer Agent - Fetches news articles and produces structured summaries",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = NewsSummarizerAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        topic: str = typer.Option("artificial intelligence", "--topic", help="News topic to search"),
        count: int = typer.Option(5, "--count", help="Number of articles to fetch"),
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
        agent = NewsSummarizerAgent(config=cfg)

        input = AgentInput(query=topic, context={"count": count})

        console.print(f"[bold cyan]Fetching news about: {topic}[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]NEWS BRIEFING: {topic.upper()}[/bold green]")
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


app = create_news_summarizer_cli()


if __name__ == "__main__":
    app()