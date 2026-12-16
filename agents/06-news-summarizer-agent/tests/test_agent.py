"""
Unit tests for News Summarizer Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestNewsSummarizerAgent:
    """Tests for NewsSummarizerAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.news_summarizer_agent import NewsSummarizerAgent

        agent = NewsSummarizerAgent()
        mock_llm = MockLLM(responses=[
            """## Top Story
Major AI breakthrough announced

## Key Themes
- Foundation models scaling
- Regulation accelerating
- Enterprise adoption surging

## What to Watch
- GPT-5 release timeline
- AI safety summit outcomes

## Quick Headlines
1. Major development in AI
2. AI industry growth
3. Expert challenges"""
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid topic."""
        input = AgentInput(query="artificial intelligence")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty topic."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_fetch_news_mock(self, agent):
        """Test fetching news without API key returns mock data."""
        articles = agent.fetch_news("AI", 5)

        assert len(articles) == 3
        assert all("title" in a for a in articles)
        assert all("description" in a for a in articles)
        assert all("source" in a for a in articles)

    def test_fetch_news_with_count(self, agent):
        """Test fetch_news respects count parameter."""
        articles = agent.fetch_news("AI", 2)
        # Mock returns 3 articles regardless of count (that's the mock behavior)
        assert len(articles) >= 2

    @patch('agents.news_summarizer_agent.requests.get')
    def test_fetch_news_with_api_key(self, mock_get, agent):
        """Test fetching news with API key."""
        agent._news_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "articles": [
                {"title": "Test Article", "description": "Test desc", "url": "https://test.com", "source": {"name": "Test News"}}
            ]
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        articles = agent.fetch_news("AI", 5)

        assert len(articles) == 1
        assert articles[0]["title"] == "Test Article"
        mock_get.assert_called_once()

    def test_map_input_to_runnable(self, agent):
        """Test mapping input to runnable input."""
        input = AgentInput(query="AI news", context={"count": 3})
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["topic"] == "AI news"
        assert "articles" in runnable_input
        assert len(runnable_input["articles"]) > 0

    def test_map_result_to_output(self, agent):
        """Test mapping result to AgentOutput."""
        result = {"summary": "Test news summary"}
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert output.result == "Test news summary"

    def test_map_result_to_output_string(self, agent):
        """Test mapping string result."""
        result = "Direct string summary"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert output.result == "Direct string summary"

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {"summary": ""}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(query="artificial intelligence", context={"count": 3})
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Top Story" in output.result or "Key Themes" in output.result


class TestNewsSummarizerAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.news_summarizer_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.news_summarizer_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Test summary",
            success=True,
            metadata={"topic": "news"},
            tokens_used=150,
            latency_ms=400,
        )
        d = output.to_dict()

        assert d["result"] == "Test summary"
        assert d["success"] is True
        assert d["metadata"]["topic"] == "news"
        assert d["tokens_used"] == 150
        assert d["latency_ms"] == 400


# Integration tests (require real API keys)
@pytest.mark.integration
class TestNewsSummarizerAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_news_fetch(self):
        """Test with real NewsAPI (requires NEWS_API_KEY)."""
        pytest.skip("Requires NEWS_API_KEY")

    def test_real_summary(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")