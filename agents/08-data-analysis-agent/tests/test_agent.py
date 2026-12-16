"""
Unit tests for Data Analysis Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import tempfile
import os
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestDataAnalysisAgent:
    """Tests for DataAnalysisAgent."""

    @pytest.fixture
    def agent(self, tmp_path):
        """Create agent with mocked LLM and temp CSV."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.data_analysis_agent import DataAnalysisAgent, create_sample_data

        # Create temp CSV file
        csv_file = tmp_path / "test_data.csv"
        create_sample_data(str(csv_file))

        agent = DataAnalysisAgent(file_path=str(csv_file))
        mock_llm = MockLLM(responses=[
            '{"output": "Total revenue by product: Laptop $1000, Phone $500"}'
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid question."""
        input = AgentInput(query="What is the total revenue?")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty question."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_create_sample_data(self, tmp_path):
        """Test sample data creation."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.data_analysis_agent import create_sample_data

        csv_file = tmp_path / "sample.csv"
        df = create_sample_data(str(csv_file))

        assert csv_file.exists()
        assert len(df) == 200
        assert "product" in df.columns
        assert "region" in df.columns
        assert "revenue" in df.columns

    def test_load_data_csv(self, agent, tmp_path):
        """Test loading CSV data."""
        csv_file = tmp_path / "test.csv"
        import pandas as pd
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        df.to_csv(csv_file, index=False)

        agent._file_path = str(csv_file)
        agent._load_data()

        assert agent._df is not None
        assert len(agent._df) == 2

    def test_load_data_excel(self, agent, tmp_path):
        """Test loading Excel data."""
        xlsx_file = tmp_path / "test.xlsx"
        import pandas as pd
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        df.to_excel(xlsx_file, index=False)

        agent._file_path = str(xlsx_file)
        agent._load_data()

        assert agent._df is not None
        assert len(agent._df) == 2

    def test_map_input_to_runnable(self, agent):
        """Test mapping input to runnable input."""
        input = AgentInput(query="What is the average revenue?")
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["input"] == "What is the average revenue?"

    def test_map_result_to_output(self, agent):
        """Test mapping result to AgentOutput."""
        result = {"output": "Test analysis result"}
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert output.result == "Test analysis result"
        assert "file_path" in output.metadata

    def test_map_result_to_output_string(self, agent):
        """Test mapping string result."""
        result = "Direct string result"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert output.result == "Direct string result"

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {"output": ""}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(query="What is the total revenue?")
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True


class TestDataAnalysisAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.data_analysis_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.data_analysis_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Analysis result",
            success=True,
            metadata={"file_path": "data.csv", "rows": 100, "columns": ["a", "b"]},
            tokens_used=200,
            latency_ms=500,
        )
        d = output.to_dict()

        assert d["result"] == "Analysis result"
        assert d["success"] is True
        assert d["metadata"]["file_path"] == "data.csv"
        assert d["metadata"]["rows"] == 100
        assert d["tokens_used"] == 200
        assert d["latency_ms"] == 500


# Integration tests (require real API keys)
@pytest.mark.integration
class TestDataAnalysisAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_analysis(self):
        """Test with real LLM and data (requires API keys)."""
        pytest.skip("Requires real API keys")