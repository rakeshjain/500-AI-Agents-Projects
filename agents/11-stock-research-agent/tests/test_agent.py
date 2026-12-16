"""
Unit tests for Stock Research Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestStockResearchAgent:
    """Tests for StockResearchAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.stock_research_agent import StockResearchAgent, format_number

        agent = StockResearchAgent()
        mock_llm = MockLLM(responses=[
            """## Investment Thesis
Apple maintains strong ecosystem lock-in with high-margin services revenue growing steadily.

## Key Strengths
- Unmatched ecosystem integration
- Massive cash reserves
- Growing services revenue

## Key Risks
- China revenue concentration
- iPhone sales saturation
- Regulatory pressure

## Valuation Assessment
Trading at ~28x P/E, premium to market but justified by quality earnings.

## Verdict: HOLD
Strong fundamentals but limited upside at current levels."""
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid ticker."""
        input = AgentInput(query="AAPL")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty ticker."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_format_number(self):
        """Test number formatting."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.stock_research_agent import format_number

        assert format_number(1_500_000_000_000) == "$1.50T"
        assert format_number(1_500_000_000) == "$1.50B"
        assert format_number(1_500_000) == "$1.50M"
        assert format_number(150.50) == "$150.50"
        assert format_number("N/A") == "N/A"

    @patch('agents.stock_research_agent.yf.Ticker')
    def test_get_stock_data_success(self, mock_ticker, agent):
        """Test fetching stock data successfully."""
        mock_info = {
            "longName": "Apple Inc.",
            "sector": "Technology",
            "industry": "Consumer Electronics",
            "currentPrice": 175.43,
            "marketCap": 2_850_000_000_000,
            "trailingPE": 28.5,
            "forwardPE": 26.2,
            "pegRatio": 1.8,
            "revenueGrowth": 0.05,
            "profitMargins": 0.25,
            "dividendYield": 0.0052,
            "fiftyTwoWeekHigh": 198.23,
            "fiftyTwoWeekLow": 124.17,
            "recommendationKey": "buy",
            "targetMeanPrice": 200.00,
            "longBusinessSummary": "Apple Inc. designs, manufactures, and markets smartphones..."
        }
        mock_stock = MagicMock()
        mock_stock.info = mock_info
        mock_ticker.return_value = mock_stock

        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.stock_research_agent import get_stock_data

        data = get_stock_data("AAPL")

        assert data["ticker"] == "AAPL"
        assert data["name"] == "Apple Inc."
        assert data["price"] == 175.43
        assert data["market_cap"] == 2_850_000_000_000
        assert data["pe_ratio"] == 28.5

    @patch('agents.stock_research_agent.yf.Ticker')
    def test_get_stock_data_error(self, mock_ticker, agent):
        """Test handling of yfinance errors."""
        mock_ticker.side_effect = Exception("Network error")

        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.stock_research_agent import get_stock_data

        data = get_stock_data("INVALID")

        assert data["ticker"] == "INVALID"
        assert "error" in data

    def test_map_input_to_runnable(self, agent):
        """Test mapping input to runnable input."""
        with patch('agents.stock_research_agent.get_stock_data') as mock_get:
            mock_get.return_value = {"ticker": "AAPL", "price": 175.43}

            input = AgentInput(query="AAPL")
            runnable_input = agent.map_input_to_runnable(input)

            assert runnable_input["ticker"] == "AAPL"
            assert "data" in runnable_input
            mock_get.assert_called_once_with("AAPL")

    def test_map_result_to_output(self, agent):
        """Test mapping result to AgentOutput."""
        result = {
            "analysis": "## Investment Thesis\nTest thesis\n\n## Verdict: HOLD\nTest reasoning",
            "data": {
                "ticker": "AAPL",
                "name": "Apple Inc.",
                "price": 175.43,
                "market_cap": 2_850_000_000_000,
                "sector": "Technology",
            }
        }
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Apple Inc." in output.result
        assert "AAPL" in output.result
        assert "HOLD" in output.result
        assert output.metadata["ticker"] == "AAPL"

    def test_map_result_to_output_error(self, agent):
        """Test mapping error result."""
        result = {
            "analysis": "Error fetching data: Network error",
            "data": {"error": "Network error"}
        }
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Error" in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.error == "No analysis generated"

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        with patch('agents.stock_research_agent.get_stock_data') as mock_get:
            mock_get.return_value = {
                "ticker": "AAPL",
                "name": "Apple Inc.",
                "price": 175.43,
                "market_cap": 2_850_000_000_000,
                "sector": "Technology",
                "industry": "Consumer Electronics",
                "pe_ratio": 28.5,
                "forward_pe": 26.2,
                "peg_ratio": 1.8,
                "52w_high": 198.23,
                "52w_low": 124.17,
                "analyst_rating": "buy",
                "target_price": 200.00,
                "dividend_yield": 0.0052,
                "description": "Apple Inc. designs..."
            }

            input = AgentInput(query="AAPL")
            output = agent.execute(input)

            assert_valid_agent_output(output)
            assert output.success is True
            assert "Apple Inc." in output.result
            assert "AAPL" in output.result


class TestStockResearchAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.stock_research_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.stock_research_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Stock analysis",
            success=True,
            metadata={"ticker": "AAPL", "price": 175.43, "sector": "Technology"},
            tokens_used=200,
            latency_ms=500,
        )
        d = output.to_dict()

        assert d["result"] == "Stock analysis"
        assert d["success"] is True
        assert d["metadata"]["ticker"] == "AAPL"
        assert d["tokens_used"] == 200
        assert d["latency_ms"] == 500


# Integration tests (require real API keys)
@pytest.mark.integration
class TestStockResearchAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_stock_data(self):
        """Test with real yfinance data."""
        pytest.skip("Requires real API keys")

    def test_real_analysis(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")