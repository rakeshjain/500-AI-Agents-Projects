"""
Unit tests for Code Review Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
from pathlib import Path
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestCodeReviewAgent:
    """Tests for CodeReviewAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.code_review_agent import CodeReviewAgent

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
        # Patch the runnable's LLM
        original_build = agent.build_runnable
        runnable = original_build()
        # The runnable uses get_llm internally, so we patch that
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid code."""
        input = AgentInput(query="def foo(): pass")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty code."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_map_input_to_runnable_file(self, agent, tmp_path):
        """Test mapping file input to runnable input."""
        # Create temp file
        test_file = tmp_path / "test.py"
        test_file.write_text("def hello():\n    return 'world'")

        input = AgentInput(
            query="",  # Empty query, file in context
            context={"file_path": str(test_file), "language": "python"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["code"] == "def hello():\n    return 'world'"
        assert runnable_input["language"] == "python"

    def test_map_input_to_runnable_inline(self, agent):
        """Test mapping inline code to runnable input."""
        input = AgentInput(
            query="def add(a, b): return a + b",
            context={"language": "python"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["code"] == "def add(a, b): return a + b"
        assert runnable_input["language"] == "python"

    def test_map_input_language_detection(self, agent, tmp_path):
        """Test language detection from file extension."""
        test_file = tmp_path / "test.js"
        test_file.write_text("function hello() { return 'world'; }")

        input = AgentInput(
            query="",
            context={"file_path": str(test_file)}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["language"] == "javascript"

    def test_map_result_to_output(self, agent):
        """Test mapping LLM result to AgentOutput."""
        result = {"review": "Test review content"}
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert output.result == "Test review content"

    def test_map_result_to_output_string(self, agent):
        """Test mapping string result to AgentOutput."""
        result = "Direct string review"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert output.result == "Direct string review"

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result to AgentOutput."""
        result = {"review": ""}
        output = agent.map_result_to_output(result)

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
            query="",
            context={"file_path": str(test_file), "language": "python"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True

    def test_agent_execute_empty_code(self, agent):
        """Test agent handles empty code gracefully."""
        input = AgentInput(query="", context={"language": "python"})
        output = agent.execute(input)

        # Validation should fail
        assert_valid_agent_output(output)
        assert output.success is False


class TestCodeReviewAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.code_review_agent import app

        assert app is not None


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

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