"""
Unit tests for PDF Q&A Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestPDFQAAgent:
    """Tests for PDFQAAgent."""

    @pytest.fixture
    def agent(self, tmp_path):
        """Create agent with mocked LLM and temp PDF."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.pdf_qa_agent import PDFQAAgent

        # Create a dummy PDF file
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_text("dummy content")

        agent = PDFQAAgent(pdf_path=str(pdf_file))
        mock_llm = MockLLM(responses=[
            "Test answer from PDF content."
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    @pytest.fixture
    def mock_index(self):
        """Create a mock VectorStoreIndex."""
        mock = MagicMock()
        mock.as_query_engine.return_value = MagicMock()
        mock.as_chat_engine.return_value = MagicMock()
        return mock

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid query."""
        input = AgentInput(query="test question")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty query."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_build_index_missing_pdf(self):
        """Test build_index fails when PDF path not set."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.pdf_qa_agent import PDFQAAgent

        agent = PDFQAAgent(pdf_path=None)
        with pytest.raises(ValueError, match="PDF path is required"):
            agent.build_index()

    def test_build_index_nonexistent_pdf(self):
        """Test build_index fails when PDF doesn't exist."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.pdf_qa_agent import PDFQAAgent

        agent = PDFQAAgent(pdf_path="/nonexistent/path.pdf")
        with pytest.raises(FileNotFoundError):
            agent.build_index()

    def test_map_input_to_query(self, agent):
        """Test mapping input to query string."""
        input = AgentInput(query="What is the main finding?")
        query = agent.map_input_to_query(input)
        assert query == "What is the main finding?"

    def test_map_response_to_output_with_sources(self, agent):
        """Test mapping response with source nodes to AgentOutput."""
        # Create mock response with source nodes
        mock_node = MagicMock()
        mock_node.metadata = {"file_path": "test.pdf"}

        mock_response = MagicMock()
        mock_response.response = "Test answer"
        mock_response.source_nodes = [mock_node]

        output = agent.map_response_to_output(mock_response, AgentInput(query="test"))

        assert output.success is True
        assert output.result == "Test answer"
        assert output.metadata["sources"] == ["test.pdf"]

    def test_map_response_to_output_without_sources(self, agent):
        """Test mapping response without source nodes."""
        mock_response = MagicMock()
        mock_response.response = "Test answer"
        mock_response.source_nodes = []

        output = agent.map_response_to_output(mock_response, AgentInput(query="test"))

        assert output.success is True
        assert output.result == "Test answer"
        assert output.metadata == {}

    def test_map_response_to_output_string(self, agent):
        """Test mapping string response."""
        output = agent.map_response_to_output("Direct string", AgentInput(query="test"))

        assert output.success is True
        assert output.result == "Direct string"

    def test_map_response_to_output_empty(self, agent):
        """Test mapping empty response."""
        mock_response = MagicMock()
        mock_response.response = ""

        output = agent.map_response_to_output(mock_response, AgentInput(query="test"))

        assert output.success is False
        assert output.result == ""


class TestPDFQAAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.pdf_qa_agent import app

        assert app is not None


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Test answer",
            success=True,
            metadata={"sources": ["doc.pdf"]},
            tokens_used=100,
            latency_ms=200,
        )
        d = output.to_dict()

        assert d["result"] == "Test answer"
        assert d["success"] is True
        assert d["metadata"]["sources"] == ["doc.pdf"]
        assert d["tokens_used"] == 100
        assert d["latency_ms"] == 200


# Integration tests (require real API keys and PDF files)
@pytest.mark.integration
class TestPDFQAAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_pdf_indexing(self):
        """Test with real PDF and LLM (requires API keys)."""
        pytest.skip("Requires real API keys and PDF file")

    def test_real_query(self):
        """Test with real query (requires API keys)."""
        pytest.skip("Requires real API keys")