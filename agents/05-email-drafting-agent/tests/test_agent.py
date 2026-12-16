"""
Unit tests for Email Drafting Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestEmailDraftingAgent:
    """Tests for EmailDraftingAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.email_drafting_agent import EmailDraftingAgent

        agent = EmailDraftingAgent()
        mock_llm = MockLLM(responses=[
            """Subject: Test Subject

Hi [Recipient],

Test email body content.

Best regards,
[Your Name]""",
            "Analysis: Purpose is to follow up. Key points: demo, proposal. CTA: Schedule call."
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid context."""
        input = AgentInput(query="Follow up on meeting")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty context."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_tone_presets(self, agent):
        """Test tone presets are defined."""
        assert "professional" in agent.TONE_PRESETS
        assert "friendly" in agent.TONE_PRESETS
        assert "concise" in agent.TONE_PRESETS
        assert "persuasive" in agent.TONE_PRESETS
        assert "apologetic" in agent.TONE_PRESETS
        assert "follow-up" in agent.TONE_PRESETS

    def test_map_input_to_kickoff(self, agent):
        """Test mapping input to crew kickoff arguments."""
        input = AgentInput(
            query="Follow up on proposal",
            context={"tone": "professional", "recipient": "client"}
        )
        kickoff = agent.map_input_to_kickoff(input)

        assert kickoff["context"] == "Follow up on proposal"
        assert kickoff["recipient"] == "client"
        assert "professional" in kickoff["tone"].lower()

    def test_map_input_to_kickoff_tone_preset(self, agent):
        """Test tone preset expansion."""
        input = AgentInput(
            query="Test",
            context={"tone": "professional", "recipient": "client"}
        )
        kickoff = agent.map_input_to_kickoff(input)

        assert "formal" in kickoff["tone"].lower() or "courteous" in kickoff["tone"].lower()

    def test_map_input_to_kickoff_defaults(self, agent):
        """Test default values for missing context."""
        input = AgentInput(query="Test context")
        kickoff = agent.map_input_to_kickoff(input)

        assert kickoff["context"] == "Test context"
        assert kickoff["recipient"] == "a potential client"
        assert kickoff["tone"]  # Should have some default tone

    def test_map_result_to_output(self, agent):
        """Test mapping crew result to AgentOutput."""
        result = "Subject: Test\n\nHi,\n\nBody\n\nBest,\nName"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Subject:" in output.result
        assert output.metadata["format"] == "email"

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = ""
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(
            query="Follow up on product demo",
            context={"tone": "professional", "recipient": "client"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Subject:" in output.result or "Hi" in output.result


class TestEmailDraftingAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.email_drafting_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.email_drafting_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names
        assert "tones" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Subject: Test\n\nBody",
            success=True,
            metadata={"tone": "professional", "format": "email"},
            tokens_used=200,
            latency_ms=500,
        )
        d = output.to_dict()

        assert d["result"] == "Subject: Test\n\nBody"
        assert d["success"] is True
        assert d["metadata"]["tone"] == "professional"
        assert d["tokens_used"] == 200
        assert d["latency_ms"] == 500


# Integration tests (require real API keys)
@pytest.mark.integration
class TestEmailDraftingAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_email_draft(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")