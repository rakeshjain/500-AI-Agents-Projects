"""
Unit tests for SQL Query Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import tempfile
import os
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestSQLQueryAgent:
    """Tests for SQLQueryAgent."""

    @pytest.fixture
    def agent(self, tmp_path):
        """Create agent with mocked LLM and temp database."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.sql_query_agent import SQLQueryAgent, create_demo_database

        # Create temp database
        db_file = tmp_path / "test.db"
        create_demo_database(str(db_file))

        agent = SQLQueryAgent(db_path=str(db_file), read_only=True)
        mock_llm = MockLLM(responses=[
            '{"output": "There are 2 customers from USA."}'
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid query."""
        input = AgentInput(query="How many customers?")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty query."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_create_demo_database(self, tmp_path):
        """Test demo database creation."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.sql_query_agent import create_demo_database

        db_file = tmp_path / "demo.db"
        create_demo_database(str(db_file))

        assert db_file.exists()

        # Verify tables exist
        import sqlite3
        conn = sqlite3.connect(str(db_file))
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cur.fetchall()]
        conn.close()

        assert "customers" in tables
        assert "products" in tables
        assert "orders" in tables

    def test_sqlite_uri_read_only(self):
        """Test SQLite URI generation for read-only mode."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.sql_query_agent import sqlite_uri

        uri = sqlite_uri("/path/to/db.sqlite", read_only=True)
        assert "mode=ro" in uri
        assert "uri=true" in uri

    def test_sqlite_uri_read_write(self):
        """Test SQLite URI generation for read-write mode."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.sql_query_agent import sqlite_uri

        uri = sqlite_uri("/path/to/db.sqlite", read_only=False)
        assert "mode=ro" not in uri
        assert uri.startswith("sqlite:///")

    def test_map_input_to_runnable(self, agent):
        """Test mapping input to runnable input."""
        input = AgentInput(query="How many customers?")
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["input"] == "How many customers?"

    def test_map_result_to_output(self, agent):
        """Test mapping agent result to AgentOutput."""
        result = {"output": "Test answer"}
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert output.result == "Test answer"
        assert "db_path" in output.metadata
        assert "tables" in output.metadata

    def test_map_result_to_output_string(self, agent):
        """Test mapping string result."""
        result = "Direct string answer"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert output.result == "Direct string answer"

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {"output": ""}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute_single_question(self, agent):
        """Test full agent execution with single question."""
        input = AgentInput(query="How many customers from USA?")
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "USA" in output.result or "customers" in output.result.lower()


class TestSQLQueryAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.sql_query_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.sql_query_agent import app

        # Check for info and tables commands
        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names
        assert "tables" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Test answer",
            success=True,
            metadata={"db_path": "test.db", "tables": ["customers", "orders"]},
            tokens_used=150,
            latency_ms=300,
        )
        d = output.to_dict()

        assert d["result"] == "Test answer"
        assert d["success"] is True
        assert d["metadata"]["db_path"] == "test.db"
        assert "customers" in d["metadata"]["tables"]
        assert d["tokens_used"] == 150
        assert d["latency_ms"] == 300


# Integration tests (require real API keys)
@pytest.mark.integration
class TestSQLQueryAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_query(self):
        """Test with real LLM and database (requires API keys)."""
        pytest.skip("Requires real API keys")

    def test_real_database(self):
        """Test with real database file."""
        pytest.skip("Requires real database")