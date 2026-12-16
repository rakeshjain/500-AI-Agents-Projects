"""
Unit tests for Customer Support Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestCustomerSupportAgent:
    """Tests for CustomerSupportAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.customer_support_agent import CustomerSupportAgent

        agent = CustomerSupportAgent()
        mock_llm = MockLLM(responses=[
            "I can help you reset your password. Go to the login page and click 'Forgot Password'.",
            "I understand your concern. I'm connecting you with a senior support specialist. Case ID: #12345."
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid query."""
        input = AgentInput(query="How do I reset my password?")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty query."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_escalation_keywords(self):
        """Test escalation keyword list."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.customer_support_agent import ESCALATION_KEYWORDS

        assert "refund" in ESCALATION_KEYWORDS
        assert "lawsuit" in ESCALATION_KEYWORDS
        assert "fraud" in ESCALATION_KEYWORDS
        assert "data loss" in ESCALATION_KEYWORDS

    @patch('agents.customer_support_agent.FAISS')
    @patch('agents.customer_support_agent.OpenAIEmbeddings')
    def test_build_vectorstore(self, mock_embeddings, mock_faiss, agent):
        """Test vectorstore building."""
        mock_vectorstore = MagicMock()
        mock_faiss.from_documents.return_value = mock_vectorstore
        mock_embeddings.return_value = MagicMock()

        agent._kb_dir = None
        agent._build_vectorstore()

        assert agent._vectorstore is not None
        mock_faiss.from_documents.assert_called_once()

    def test_load_kb_texts_sample(self, agent):
        """Test loading sample knowledge base."""
        agent._kb_dir = None
        texts = agent._load_kb_texts()

        assert len(texts) == 8
        assert "CloudSync Pro" in texts[0]
        assert "Pricing" in texts[1]

    def test_load_kb_texts_custom(self, agent, tmp_path):
        """Test loading custom knowledge base."""
        # Create temp directory with .txt and .md files
        (tmp_path / "doc1.txt").write_text("Product info here")
        (tmp_path / "doc2.md").write_text("# FAQ\nContent here")
        (tmp_path / "ignore.pdf").write_text("Should be ignored")

        agent._kb_dir = str(tmp_path)
        texts = agent._load_kb_texts()

        assert len(texts) == 2
        assert "Product info" in texts[0]
        assert "FAQ" in texts[1]

    def test_load_kb_texts_empty(self, agent, tmp_path):
        """Test loading empty knowledge base raises error."""
        agent._kb_dir = str(tmp_path)
        with pytest.raises(ValueError, match="No .txt or .md files found"):
            agent._load_kb_texts()

    def test_load_kb_texts_nonexistent(self, agent):
        """Test loading nonexistent directory raises error."""
        agent._kb_dir = "/nonexistent/path"
        with pytest.raises(ValueError, match="does not exist"):
            agent._load_kb_texts()

    def test_map_input_to_state(self, agent):
        """Test mapping input to state."""
        input = AgentInput(query="How do I reset password?")
        state = agent.map_input_to_state(input)

        assert state["user_input"] == "How do I reset password?"
        assert state["messages"] == []
        assert state["escalate"] is False

    def test_map_state_to_output_normal(self, agent):
        """Test mapping normal response state to output."""
        state = {
            "response": "You can reset your password by clicking 'Forgot Password'.",
            "escalate": False,
            "retrieved_context": "Password reset info\nMore info"
        }
        output = agent.map_state_to_output(state)

        assert output.success is True
        assert "Forgot Password" in output.result
        assert output.metadata["escalated"] is False

    def test_map_state_to_output_escalated(self, agent):
        """Test mapping escalated response state to output."""
        state = {
            "response": "I'm connecting you with a specialist. Case ID: #12345.",
            "escalate": True,
            "retrieved_context": "Refund info"
        }
        output = agent.map_state_to_output(state)

        assert output.success is True
        assert "[ESCALATED]" in output.result
        assert output.metadata["escalated"] is True

    def test_map_state_to_output_empty(self, agent):
        """Test mapping empty response."""
        state = {"response": "", "escalate": False}
        output = agent.map_state_to_output(state)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute_normal(self, agent):
        """Test full agent execution for normal query."""
        # Mock vectorstore
        mock_vectorstore = MagicMock()
        mock_vectorstore.similarity_search.return_value = [
            MagicMock(page_content="Password reset: Go to login page, click 'Forgot Password'"),
        ]
        agent._vectorstore = mock_vectorstore

        mock_llm = MockLLM(responses=[
            "Go to the login page and click 'Forgot Password' to reset your password."
        ])
        agent.get_llm = lambda **kwargs: mock_llm

        input = AgentInput(query="How do I reset my password?")
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Forgot Password" in output.result or "password" in output.result.lower()
        assert output.metadata["escalated"] is False

    def test_agent_execute_escalation(self, agent):
        """Test agent execution with escalation keyword."""
        # Mock vectorstore
        mock_vectorstore = MagicMock()
        mock_vectorstore.similarity_search.return_value = [
            MagicMock(page_content="Refund policy: 14 days"),
        ]
        agent._vectorstore = mock_vectorstore

        mock_llm = MockLLM(responses=[
            "I understand your concern. I'm connecting you with a senior support specialist. Case ID: #12345."
        ])
        agent.get_llm = lambda **kwargs: mock_llm

        input = AgentInput(query="I want a refund, this is fraud!")
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert output.metadata["escalated"] is True


class TestCustomerSupportAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.customer_support_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.customer_support_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names
        assert "escalation-keywords" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Support response",
            success=True,
            metadata={"escalated": False, "retrieved_chunks": 3},
            tokens_used=150,
            latency_ms=400,
        )
        d = output.to_dict()

        assert d["result"] == "Support response"
        assert d["success"] is True
        assert d["metadata"]["escalated"] is False
        assert d["tokens_used"] == 150
        assert d["latency_ms"] == 400


# Integration tests (require real API keys)
@pytest.mark.integration
class TestCustomerSupportAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_support(self):
        """Test with real LLM and vectorstore (requires API keys)."""
        pytest.skip("Requires real API keys")