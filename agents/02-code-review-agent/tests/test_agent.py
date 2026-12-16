"""
Unit tests for Code Review Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import sys
from pathlib import Path

# Add shared/tests to path for test utilities
shared_tests_path = Path(__file__).parent.parent.parent.parent / "shared" / "tests"
sys.path.insert(0, str(shared_tests_path))

import importlib.util  # noqa: E402

import pytest  # noqa: E402
from agent_core.base_agent import AgentInput, AgentOutput  # noqa: E402
from mock_llm import MockLLM  # noqa: E402
from test_helpers import assert_valid_agent_output  # noqa: E402


class TestCodeReviewAgent:
    """Tests for CodeReviewAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        agent_path = Path(__file__).parent.parent / "agent.py"
        spec = importlib.util.spec_from_file_location("agent", str(agent_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        CodeReviewAgent = module.CodeReviewAgent

        agent = CodeReviewAgent()
        mock_llm = MockLLM(responses=[
            """## Overall: 🟡 Needs Work

### 1. Bugs & Correctness
- Division by zero not handled

### 2. Security Issues
- No input validation

### 3. Performance
- No caching

### 4. Code Style
- Missing type hints

### 5. Improvements
- Add type hints: def divide(a: float, b: float) -> float
- Raise ValueError for b == 0"""
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid code."""
        input = AgentInput(query="def foo(): pass")
        result = agent.validate_input(input)
        assert result.is_valid is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty code."""
        with pytest.raises(ValueError, match="query cannot be empty"):
            AgentInput(query="")

    def test_map_input_to_state_file(self, agent, tmp_path):
        """Test mapping file input to graph state."""
        # Create temp file
        test_file = tmp_path / "test.py"
        test_file.write_text("def hello():\n    return 'world'")

        input = AgentInput(
            query="Review this file",
            context={"file_path": str(test_file), "language": "python"}
        )
        state = agent.map_input_to_state(input)

        assert state["code"] == "def hello():\n    return 'world'"
        assert state["language"] == "python"
        assert state["messages"] == []
        assert state["review"] == ""

    def test_map_input_to_state_inline(self, agent):
        """Test mapping inline code to graph state."""
        input = AgentInput(
            query="def add(a, b): return a + b",
            context={"language": "python"}
        )
        state = agent.map_input_to_state(input)

        assert state["code"] == "def add(a, b): return a + b"
        assert state["language"] == "python"

    def test_map_input_language_detection(self, agent, tmp_path):
        """Test language detection from file extension."""
        test_file = tmp_path / "test.js"
        test_file.write_text("function hello() { return 'world'; }")

        input = AgentInput(
            query="Review this file",
            context={"file_path": str(test_file)}
        )
        state = agent.map_input_to_state(input)

        assert state["language"] == "javascript"

    def test_map_state_to_output(self, agent):
        """Test mapping LLM result to AgentOutput."""
        state = {"review": "Test review content"}
        output = agent.map_state_to_output(state)

        assert output.success is True
        assert output.result == "Test review content"

    def test_map_state_to_output_empty(self, agent):
        """Test mapping empty result to AgentOutput."""
        state = {"review": ""}
        output = agent.map_state_to_output(state)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute_inline(self, agent):
        """Test full agent execution with inline code."""
        input = AgentInput(
            query="def divide(a, b): return a / b",
            context={"language": "python"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Division by zero" in output.result or "zero-division" in output.result.lower()

    def test_agent_execute_file(self, agent, tmp_path):
        """Test full agent execution with file."""
        test_file = tmp_path / "test.py"
        test_file.write_text("def foo():\n    return 'bar'")

        input = AgentInput(
            query="Review this file",
            context={"file_path": str(test_file), "language": "python"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True

    def test_agent_execute_empty_code(self, agent):
        """Test agent handles valid code."""
        input = AgentInput(query="def foo(): pass", context={"language": "python"})
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True


class TestCodeReviewAgentCLI:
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

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""

        output = AgentOutput(
            result="Test review",
            success=True,
            metadata={"language": "python"},
            tokens_used=150,
            latency_ms=300,
        )
        d = output.to_dict()

        assert d["result"] == "Test review"
        assert d["success"] is True
        assert d["metadata"]["language"] == "python"
        assert d["tokens_used"] == 150
        assert d["latency_ms"] == 300


# Integration tests (require real API keys)
@pytest.mark.integration
class TestCodeReviewAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_review(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")
