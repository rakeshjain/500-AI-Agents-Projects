"""
Unit tests for Unit Test Generator Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
import tempfile
import os
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestUnitTestGeneratorAgent:
    """Tests for UnitTestGeneratorAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.unit_test_generator_agent import UnitTestGeneratorAgent

        agent = UnitTestGeneratorAgent()
        mock_llm = MockLLM(responses=[
            """import pytest
from unittest.mock import MagicMock, patch
from sample_module import calculate_discount, find_longest_word, ShoppingCart


class TestCalculateDiscount:
    \"\"\"Tests for calculate_discount function.\"\"\"

    @pytest.mark.parametrize("price,discount,expected", [
        (100.0, 20.0, 80.0),
        (50.0, 0.0, 50.0),
        (200.0, 100.0, 0.0),
    ])
    def test_happy_path(self, price, discount, expected):
        \"\"\"Test normal discount calculations.\"\"\"
        result = calculate_discount(price, discount)
        assert result == pytest.approx(expected)

    def test_negative_price_raises_error(self):
        \"\"\"Test negative price raises ValueError.\"\"\"
        with pytest.raises(ValueError, match="Price cannot be negative"):
            calculate_discount(-10.0, 10.0)


class TestFindLongestWord:
    \"\"\"Tests for find_longest_word function.\"\"\"

    def test_happy_path(self):
        \"\"\"Test normal text input.\"\"\"
        assert find_longest_word("hello world") == "hello"

    def test_empty_string(self):
        \"\"\"Test empty string edge case.\"\"\"
        assert find_longest_word("") == ""


class TestShoppingCart:
    \"\"\"Tests for ShoppingCart class.\"\"\"

    @pytest.fixture
    def cart(self):
        \"\"\"Create a fresh cart for each test.\"\"\"
        return ShoppingCart()

    def test_add_item(self, cart):
        \"\"\"Test adding item to cart.\"\"\"
        cart.add_item("apple", 1.00, 3)
        assert cart.items["apple"] == {"price": 1.00, "quantity": 3}
"""
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid code."""
        input = AgentInput(query="def add(a, b): return a + b")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty code."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_map_input_to_runnable_direct(self, agent):
        """Test mapping direct code input."""
        input = AgentInput(
            query="def add(a, b): return a + b",
            context={"filename": "math_utils"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["code"] == "def add(a, b): return a + b"
        assert runnable_input["filename"] == "math_utils"

    @patch('builtins.open', new_callable=MagicMock)
    def test_map_input_to_runnable_file(self, mock_open, agent):
        """Test mapping file path input."""
        mock_open.return_value.__enter__.return_value.read.return_value = "def add(a, b): return a + b"

        input = AgentInput(
            query="math_utils.py",
            context={"filename": "math_utils"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert "def add(a, b): return a + b" in runnable_input["code"]
        assert runnable_input["filename"] == "math_utils"

    def test_map_result_to_output(self, agent):
        """Test mapping result to AgentOutput."""
        result = {"tests": "import pytest\ndef test_add():\n    assert add(1, 2) == 3"}
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "pytest" in output.result
        assert output.metadata["type"] == "test-generation"

    def test_map_result_to_output_with_fences(self, agent):
        """Test mapping result with markdown fences."""
        result = {"tests": "```python\nimport pytest\n\ndef test_add():\n    assert add(1, 2) == 3\n```"}
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "```" not in output.result

    def test_map_result_to_output_string(self, agent):
        """Test mapping string result."""
        result = "import pytest\ndef test_add():\n    assert add(1, 2) == 3"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "pytest" in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {"tests": ""}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(
            query="def add(a, b): return a + b",
            context={"filename": "math"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "pytest" in output.result or "test_" in output.result


class TestUnitTestGeneratorAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.unit_test_generator_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.unit_test_generator_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Generated tests",
            success=True,
            metadata={"type": "test-generation"},
            tokens_used=500,
            latency_ms=2000,
        )
        d = output.to_dict()

        assert d["result"] == "Generated tests"
        assert d["success"] is True
        assert d["metadata"]["type"] == "test-generation"
        assert d["tokens_used"] == 500
        assert d["latency_ms"] == 2000


# Integration tests (require real API keys)
@pytest.mark.integration
class TestUnitTestGeneratorAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_generation(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")