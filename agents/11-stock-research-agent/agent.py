"""
Stock Research Agent using LangChain + Yahoo Finance.

Provides comprehensive stock analysis: price data, financials,
analyst ratings, and AI-powered investment summary.

Usage:
    python agent.py --ticker AAPL
    python agent.py --ticker NVDA
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --ticker TSLA
"""

import argparse
import os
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

# Try to import yfinance
try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False


ANALYSIS_PROMPT = """You are a financial analyst. Provide a concise stock analysis covering:
- Investment Thesis (2-3 sentences)
- Key Strengths (3 bullets)
- Key Risks (3 bullets)
- Valuation Assessment
- Verdict (Buy/Hold/Sell with brief reasoning)

Keep it under 300 words. Use markdown formatting."""


def format_number(n) -> str:
    """Format large numbers for display."""
    if isinstance(n, (int, float)):
        if n >= 1e12:
            return f"${n/1e12:.2f}T"
        if n >= 1e9:
            return f"${n/1e9:.2f}B"
        if n >= 1e6:
            return f"${n/1e6:.2f}M"
        return f"${n:.2f}"
    return str(n)


def get_stock_data(ticker: str) -> dict:
    """Fetch stock data from Yahoo Finance."""
    if not HAS_YFINANCE:
        return {"ticker": ticker, "error": "yfinance not installed", "mock": True}

    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        return {
            "ticker": ticker,
            "name": info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "price": info.get("currentPrice", info.get("regularMarketPrice", 0)),
            "market_cap": info.get("marketCap", 0),
            "pe_ratio": info.get("trailingPE", "N/A"),
            "forward_pe": info.get("forwardPE", "N/A"),
            "peg_ratio": info.get("pegRatio", "N/A"),
            "revenue_growth": info.get("revenueGrowth", "N/A"),
            "profit_margin": info.get("profitMargins", "N/A"),
            "dividend_yield": info.get("dividendYield", 0),
            "52w_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52w_low": info.get("fiftyTwoWeekLow", "N/A"),
            "analyst_rating": info.get("recommendationKey", "N/A"),
            "target_price": info.get("targetMeanPrice", "N/A"),
            "description": info.get("longBusinessSummary", "")[:500],
        }
    except Exception as e:
        logger.error(f"Failed to fetch stock data for {ticker}: {e}")
        return {"ticker": ticker, "error": str(e)}


class StockResearchAgent(LangChainAdapter):
    """Stock Research Agent using LangChain + Yahoo Finance."""

    name = "Stock Research Agent"
    description = "Provides comprehensive stock analysis: price data, financials, analyst ratings, and AI-powered investment summary"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_runnable(self) -> Runnable:
        def analyze_stock(inputs: dict[str, Any]) -> dict[str, Any]:
            data = inputs["data"]
            ticker = inputs["ticker"]

            if data.get("error"):
                return {"analysis": f"Error fetching data: {data['error']}", "data": data}

            # Format stock info for LLM
            stock_info = "\n".join(f"{k}: {v}" for k, v in data.items() if k != "description")

            llm = get_llm(self.config, temperature=0)

            messages = [
                SystemMessage(content=ANALYSIS_PROMPT),
                HumanMessage(content=f"Analyze this stock:\n{stock_info}\n\nCompany description: {data.get('description', 'N/A')}"),
            ]

            response = llm.invoke(messages)
            return {"analysis": response.content, "data": data}

        return RunnableLambda(analyze_stock)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        ticker = input.query.upper()
        data = get_stock_data(ticker)
        logger.info(f"Fetched stock data for {ticker}")
        return {"ticker": ticker, "data": data}

    def map_result_to_output(self, result: Any) -> AgentOutput:
        if isinstance(result, dict):
            analysis = result.get("analysis", "")
            data = result.get("data", {})
        else:
            analysis = str(result)
            data = {}

        if not analysis:
            return AgentOutput(result="", success=False, error="No analysis generated")

        # Format the full output with stock data + analysis
        output_parts = []

        if data:
            output_parts.append(f"# {data.get('name', 'N/A')} ({data.get('ticker', 'N/A')})")
            output_parts.append("=" * 60)
            output_parts.append(f"**Price:** ${data.get('price', 'N/A')}  |  **Market Cap:** {format_number(data.get('market_cap', 0))}")
            output_parts.append(f"**Sector:** {data.get('sector')}  |  **Industry:** {data.get('industry')}")
            output_parts.append(f"**P/E:** {data.get('pe_ratio')}  |  **Forward P/E:** {data.get('forward_pe')}  |  **PEG:** {data.get('peg_ratio')}")
            output_parts.append(f"**52W Range:** ${data.get('52w_low')} - ${data.get('52w_high')}")
            output_parts.append(f"**Analyst:** {str(data.get('analyst_rating', 'N/A')).upper()}  |  **Target:** ${data.get('target_price', 'N/A')}")
            output_parts.append(f"**Dividend Yield:** {data.get('dividend_yield', 'N/A')}")

        output_parts.append("\n🤖 **AI Analysis:**")
        output_parts.append("-" * 40)
        output_parts.append(analysis)

        return AgentOutput(
            result="\n".join(output_parts),
            success=True,
            metadata={
                "ticker": data.get("ticker"),
                "price": data.get("price"),
                "market_cap": data.get("market_cap"),
                "sector": data.get("sector"),
            },
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_stock_research_cli():
    """Create CLI with stock-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="stock-research-agent",
        help="Stock Research Agent - Provides comprehensive stock analysis with AI-powered investment summary",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = StockResearchAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        ticker: str = typer.Argument(None, help="Stock ticker symbol (e.g., AAPL)"),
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

        if not ticker:
            console.print("[red]Ticker symbol required[/red]")
            console.print(ctx.get_help())
            raise typer.Exit(1)

        # Create fresh agent with updated config
        agent = StockResearchAgent(config=cfg)

        input = AgentInput(query=ticker)

        console.print(f"[bold cyan]Researching {ticker}...[/bold cyan]")
        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]STOCK RESEARCH: {ticker.upper()}[/bold green]")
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


app = create_stock_research_cli()


if __name__ == "__main__":
    app()