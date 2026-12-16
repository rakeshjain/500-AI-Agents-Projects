"""
Unit tests for Documentation Writer Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
import tempfile
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestDocumentationWriterAgent:
    """Tests for DocumentationWriterAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.documentation_writer_agent import DocumentationWriterAgent

        agent = DocumentationWriterAgent()
        mock_llm = MockLLM(responses=[
            """# validators

A comprehensive validation library for user inputs including email, password, username, and date parsing.

## Features
- ✅ Email validation with RFC-compliant regex
- ✅ Secure password hashing with salt
- ✅ Flexible date parsing (multiple formats)
- ✅ Username validation (length, characters)
- ✅ Password strength enforcement
- ✅ Zero external dependencies (stdlib only)

## Installation
```bash
pip install validators
```

## Quick Start
```python
from validators import validate_email, hash_password, parse_date, UserValidator
```
""",
            """import hashlib
import re
from datetime import datetime


def validate_email(email: str) -> bool:
    \"\"\"Validate email address format using RFC-compliant regex.

    Args:
        email: Email address to validate.

    Returns:
        True if valid, False otherwise.

    Example:
        >>> validate_email("user@example.com")
        True
    \"\"\"
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))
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

    def test_extract_structure(self):
        """Test AST structure extraction."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.documentation_writer_agent import extract_structure

        code = """
def add(a, b):
    return a + b

class Calculator:
    def multiply(self, x, y):
        return x * y
"""
        structure = extract_structure(code)
        assert "def add(a, b)" in structure
        assert "class Calculator:" in structure
        assert "  def multiply(self, x, y)" in structure

    def test_extract_structure_async(self):
        """Test AST structure extraction with async functions."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.documentation_writer_agent import extract_structure

        code = """
async def fetch_data(url):
    return await get(url)

class AsyncClient:
    async def post(self, data):
        return await send(data)
"""
        structure = extract_structure(code)
        assert "async def fetch_data(url)" in structure
        assert "class AsyncClient:" in structure
        assert "  async def post(self, data)" in structure

    def test_map_input_to_runnable_direct(self, agent):
        """Test mapping direct code input."""
        input = AgentInput(
            query="def add(a, b): return a + b",
            context={"filename": "math_utils", "format": "readme"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["code"] == "def add(a, b): return a + b"
        assert runnable_input["filename"] == "math_utils"
        assert runnable_input["format"] == "readme"

    @patch('builtins.open', new_callable=MagicMock)
    def test_map_input_to_runnable_file(self, mock_open, agent):
        """Test mapping file path input."""
        mock_open.return_value.__enter__.return_value.read.return_value = "def add(a, b): return a + b"

        input = AgentInput(
            query="math_utils.py",
            context={"filename": "math_utils", "format": "docstrings"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert "def add(a, b): return a + b" in runnable_input["code"]
        assert runnable_input["filename"] == "math_utils"
        assert runnable_input["format"] == "docstrings"

    def test_map_result_to_output_readme(self, agent):
        """Test mapping README result to AgentOutput."""
        result = {"readme": "# Test Module\n\nDescription here"}
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "# Test Module" in output.result

    def test_map_result_to_output_docstrings(self, agent):
        """Test mapping docstrings result to AgentOutput."""
        result = {"docstrings": "def add(a, b):\n    return a + b"}
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "def add" in output.result

    def test_map_result_to_output_both(self, agent):
        """Test mapping both README and docstrings."""
        result = {
            "readme": "# Module\n\nDescription",
            "docstrings": "def add(a, b):\n    return a + b"
        }
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Module" in output.result
        assert "def add" in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute_readme(self, agent):
        """Test full agent execution for README generation."""
        input = AgentInput(
            query="def add(a, b): return a + b",
            context={"filename": "math", "format": "readme"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "add" in output.result or "README" in output.result

    def test_agent_execute_docstrings(self, agent):
        """Test full agent execution for docstrings generation."""
        input = AgentInput(
            query="def add(a, b): return a + b",
            context={"filename": "math", "format": "docstrings"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "def add" in output.result

    def test_agent_execute_both(self, agent):
        """Test full agent execution for both formats."""
        input = AgentInput(
            query="def add(a, b): return a + b",
            context={"filename": "math", "format": "both"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True


class TestDocumentationWriterAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.documentation_writer_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.documentation_writer_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names
        assert "formats" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Documentation generated",
            success=True,
            metadata={"type": "documentation"},
            tokens_used=500,
            latency_ms=3000,
        )
        d = output.to_dict()

        assert d["result"] == "Documentation generated"
        assert d["success"] is True
        assert d["metadata"]["type"] == "documentation"
        assert d["tokens_used"] == 500
        assert d["latency_ms"] == 3000


# Integration tests (require real API keys)
@pytest.mark.integration
class TestDocumentationWriterAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_documentation(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")