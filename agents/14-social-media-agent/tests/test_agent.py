"""
Unit tests for Social Media Content Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestSocialMediaAgent:
    """Tests for SocialMediaAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.social_media_agent import SocialMediaAgent, SUPPORTED_PLATFORMS

        agent = SocialMediaAgent()
        mock_llm = MockLLM(responses=[
            """## Content Strategy
**Core Message:** AI agents are revolutionizing work
**Target Audience:** Tech professionals
**Emotional Hook:** Future is already here
**Hashtags:** #AIAgents #FutureOfWork #Tech2025 #Automation #Innovation

## Twitter/X
**Tweet 1:** 🤖 2025 is the year AI agents go mainstream. From coding assistants to research analysts, autonomous AI is handling complex workflows end-to-end. 🚀 #AIAgents #FutureOfWork

**Tweet 2:** Just watched an AI agent plan a trip, book flights, and sync to calendar — all from a single prompt. This isn't sci-fi anymore. It's Tuesday. 😱 #AI #Automation

**Thread Opener:** 1/5 The AI agent landscape in 2025 is exploding. Here's what you need to know... 🧵

## LinkedIn
The conversation around AI agents has shifted from "what if" to "when and how." In 2025, we're seeing the first wave of truly autonomous AI agents...

## Instagram
🤖 2025: The Year of AI Agents 🚀

From coding to research to trip planning — autonomous AI agents are handling complex workflows end-to-end.

#AIAgents #FutureOfWork #Tech2025 #ArtificialIntelligence #Automation #Innovation #TechTrends #SoftwareEngineering #DigitalTransformation #AIRevolution #MachineLearning #DeepLearning #LLMs #GenerativeAI #TechNews

## Facebook
AI agents are transforming how we work in 2025. From coding to research to trip planning, autonomous AI handles complex workflows end-to-end. The future of work isn't coming — it's already here. Learn more about the platforms leading this revolution. #AIAgents #FutureOfWork

## Threads
AI agents are the biggest tech story of 2025. From coding to research, autonomous AI is handling complex workflows. Here's what's happening... 🧵"""
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid topic."""
        input = AgentInput(query="AI agents in 2025")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty topic."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_supported_platforms(self):
        """Test supported platforms list."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.social_media_agent import SUPPORTED_PLATFORMS

        assert "twitter" in SUPPORTED_PLATFORMS
        assert "linkedin" in SUPPORTED_PLATFORMS
        assert "instagram" in SUPPORTED_PLATFORMS
        assert "facebook" in SUPPORTED_PLATFORMS
        assert "threads" in SUPPORTED_PLATFORMS

    def test_map_input_to_kickoff_defaults(self, agent):
        """Test mapping input with defaults."""
        input = AgentInput(query="AI agents in 2025")
        kickoff = agent.map_input_to_kickoff(input)

        assert kickoff["topic"] == "AI agents in 2025"
        assert kickoff["brand"] == "General"
        assert "twitter" in kickoff["platforms"]
        assert "linkedin" in kickoff["platforms"]
        assert "instagram" in kickoff["platforms"]

    def test_map_input_to_kickoff_custom(self, agent):
        """Test mapping input with custom values."""
        input = AgentInput(
            query="AI trends",
            context={"brand": "TechCorp", "platforms": "twitter,linkedin"}
        )
        kickoff = agent.map_input_to_kickoff(input)

        assert kickoff["topic"] == "AI trends"
        assert kickoff["brand"] == "TechCorp"
        assert "twitter" in kickoff["platforms"]
        assert "linkedin" in kickoff["platforms"]
        assert "instagram" not in kickoff["platforms"]

    def test_map_input_to_kickoff_invalid_platforms(self, agent):
        """Test filtering invalid platforms."""
        input = AgentInput(
            query="test",
            context={"platforms": "twitter,invalid,tiktok"}
        )
        kickoff = agent.map_input_to_kickoff(input)

        assert "twitter" in kickoff["platforms"]
        assert "invalid" not in kickoff["platforms"]
        assert "tiktok" not in kickoff["platforms"]
        # Should fall back to defaults
        assert "linkedin" in kickoff["platforms"]

    def test_map_result_to_output(self, agent):
        """Test mapping result to AgentOutput."""
        result = "Full social media content for all platforms"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Full social media content" in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = ""
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(
            query="AI agents in 2025",
            context={"brand": "TechCorp", "platforms": "twitter,linkedin"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "AI agents" in output.result or "twitter" in output.result.lower()


class TestSocialMediaAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.social_media_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.social_media_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names
        assert "platforms" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Social media content",
            success=True,
            metadata={"platforms": "twitter,linkedin"},
            tokens_used=500,
            latency_ms=1500,
        )
        d = output.to_dict()

        assert d["result"] == "Social media content"
        assert d["success"] is True
        assert d["metadata"]["platforms"] == "twitter,linkedin"
        assert d["tokens_used"] == 500
        assert d["latency_ms"] == 1500


# Integration tests (require real API keys)
@pytest.mark.integration
class TestSocialMediaAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_content(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")