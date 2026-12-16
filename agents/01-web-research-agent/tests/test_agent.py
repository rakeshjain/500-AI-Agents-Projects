"""
Unit tests for Web Research Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import sys
from pathlib import Path

# Add shared/tests to path for test utilities
shared_tests_path = Path(__file__).parent.parent.parent.parent / "shared" / "tests"
sys.path.insert(0, str(shared_tests_path))

import importlib.util  # noqa: E402

import pytest  # noqa: E402
from agent_core.base_agent import AgentInput  # noqa: E402
from mock_llm import MockLLM  # noqa: E402
from test_helpers import assert_valid_agent_output  # noqa: E402


class TestWebResearchAgent:
    """Tests for WebResearchAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        agent_path = Path(__file__).parent.parent / "agent.py"
        spec = importlib.util.spec_from_file_location("agent", str(agent_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        WebResearchAgent = None
        for name, obj in module.__dict__.items():
            if isinstance(obj, type) and name.endswith("Agent") and name != "Agent":
                WebResearchAgent = obj
                break
        if WebResearchAgent is None:
            raise ImportError("WebResearchAgent class not found")

        agent = WebResearchAgent()
        # Replace LLM with mock
        mock_llm = MockLLM(responses=[
            "## Summary\nTest summary\n\n## Key Findings\n- Finding 1\n- Finding 2\n\n## Sources\n- https://example.com/1"
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    @pytest.fixture
    def mock_tavily_results(self):
        """Mock Tavily search results."""
        return [
            {
                "url": "https://example.com/1",
                "title": "Test Result 1",
                "content": "This is test content for result 1. " * 10,
            },
            {
                "url": "https://example.com/2",
                "title": "Test Result 2",
                "content": "This is test content for result 2. " * 10,
            },
        ]

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid query."""
        input = AgentInput(query="test query")
        result = agent.validate_input(input)
        assert result.is_valid is True

    def test_validate_input_empty_query(self, agent):
        """Test input validation fails for empty query."""
        with pytest.raises(ValueError, match="query cannot be empty"):
            AgentInput(query="")

    def test_validate_input_whitespace_only(self, agent):
        """Test input validation fails for whitespace-only query."""
        with pytest.raises(ValueError, match="query cannot be empty"):
            AgentInput(query="   ")

    def test_validate_input_too_long(self, agent):
        """Test input validation fails for query exceeding max length."""
        long_query = "a" * 100001  # Exceeds default 100k limit
        input = AgentInput(query=long_query)
        result = agent.validate_input(input)
        assert result.is_valid is False

    def test_map_input_to_state(self, agent):
        """Test mapping AgentInput to graph state."""
        input = AgentInput(query="test query", context={"foo": "bar"})
        state = agent.map_input_to_state(input)

        assert state["query"] == "test query"
        assert state["messages"] == []
        assert state["search_results"] == []
        assert state["report"] == ""

    def test_map_state_to_output_success(self, agent):
        """Test mapping successful state to AgentOutput."""
        state = {
            "report": "Test report content",
            "search_results": [{"url": "https://example.com"}],
        }
        output = agent.map_state_to_output(state)

        assert output.success is True
        assert output.result == "Test report content"
        assert output.metadata["search_results_count"] == 1

    def test_map_state_to_output_failure(self, agent):
        """Test mapping empty state to AgentOutput."""
        state = {"report": "", "search_results": []}
        output = agent.map_state_to_output(state)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute_success(self, agent, monkeypatch):
        """Test full agent execution with mocked Tavily."""
        # Mock Tavily tool
        mock_results = [
            {"url": "https://example.com/1", "title": "Test 1", "content": "Content 1"},
            {"url": "https://example.com/2", "title": "Test 2", "content": "Content 2"},
        ]

        def mock_invoke(query):
            return mock_results

        agent._get_tavily_tool = lambda: type("MockTool", (), {"invoke": staticmethod(mock_invoke)})()

        input = AgentInput(query="test query")
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Test summary" in output.result
        assert output.metadata["search_results_count"] == 2

    def test_agent_execute_empty_results(self, agent, monkeypatch):
        """Test agent handles empty search results."""

        def mock_invoke(query):
            return []

        agent._get_tavily_tool = lambda: type("MockTool", (), {"invoke": staticmethod(mock_invoke)})()

        input = AgentInput(query="test query")
        output = agent.execute(input)

        assert_valid_agent_output(output)
        # Should still produce a report (LLM synthesizes empty results)
        assert output.success is True

    def test_agent_execute_tavily_error(self, agent, monkeypatch):
        """Test agent handles Tavily errors gracefully."""

        def mock_invoke(query):
            raise Exception("Tavily API error")

        agent._get_tavily_tool = lambda: type("MockTool", (), {"invoke": staticmethod(mock_invoke)})()

        input = AgentInput(query="test query")
        output = agent.execute(input)

        # Fail-closed: should return error output, not raise
        assert_valid_agent_output(output)
        assert output.success is False
        assert "REDACTED" in output.error or "failed" in output.error.lower()


class TestWebResearchAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import importlib.util
        agent_path = Path(__file__).parent.parent / "agent.py"
        spec = importlib.util.spec_from_file_location("agent", str(agent_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        app = module.app

        assert app is not None
        assert callable(app)


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_input_creation(self):
        """Test AgentInput creation with all fields."""
        input = AgentInput(
            query="test query",
            context={"key": "value"},
            metadata={"user_id": "123"},
        )
        assert input.query == "test query"
        assert input.context["key"] == "value"
        assert input.metadata["user_id"] == "123"

    def test_agent_input_empty_query_raises(self):
        """Test AgentInput raises on empty query."""
        with pytest.raises(ValueError, match="query cannot be empty"):
            AgentInput(query="")

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""

        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Test result",
            success=True,
            metadata={"foo": "bar"},
            tokens_used=100,
            latency_ms=200,
        )
        d = output.to_dict()

        assert d["result"] == "Test result"
        assert d["success"] is True
        assert d["metadata"]["foo"] == "bar"
        assert d["tokens_used"] == 100
        assert d["latency_ms"] == 200
        assert "timestamp" in d


# Integration test marker (requires real API keys)
@pytest.mark.integration
class TestWebResearchAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_tavily_search(self):
        """Test with real Tavily API (requires TAVILY_API_KEY)."""
        pytest.skip("Requires real API keys")

    def test_real_llm_synthesis(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")
