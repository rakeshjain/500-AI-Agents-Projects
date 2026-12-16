"""
Unit tests for Competitive Analysis Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestCompetitiveAnalysisAgent:
    """Tests for CompetitiveAnalysisAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.competitive_analysis_agent import CompetitiveAnalysisAgent

        agent = CompetitiveAnalysisAgent()
        mock_llm = MockLLM(responses=[
            "Obsidian, Roam Research, Evernote, OneNote, ClickUp",
            """Main products: Obsidian (note-taking), Strengths: Local-first, plugin ecosystem; Weaknesses: No native collaboration, steep learning curve. Pricing: Free / $8/mo sync. Target: Privacy-conscious knowledge workers.""",
            """Main products: Roam Research, Strengths: Networked thought, daily notes; Weaknesses: Steep learning curve, subscription-only. Pricing: $15/mo. Target: Networked thought enthusiasts.""",
            """Main products: Evernote, Strengths: OCR, web clipper; Weaknesses: Slow, legacy architecture. Pricing: Free / $10/mo. Target: General note-takers.""",
            """Main products: OneNote, Strengths: Office integration, freeform canvas; Weaknesses: Cluttered UI, sync issues. Pricing: Free with Office. Target: Office users.""",
            """Main products: ClickUp, Strengths: All-in-one PM, customizable; Weaknesses: Overwhelming features. Pricing: Free / $7/mo. Target: Project managers.""",
            """## Executive Summary
Notion dominates the all-in-one workspace market with its flexible block-based approach. Key competitors differentiate through specialized features.

## Competitive Landscape

| Company | Strength | Weakness | Price |
|---------|----------|----------|-------|
| Obsidian | Local-first, plugin ecosystem | No native collaboration | Free / $8/mo sync |
| Roam Research | Networked thought, daily notes | Steep learning curve | $15/mo |
| Evernote | OCR, web clipper | Slow, legacy architecture | Free / $10/mo |
| OneNote | Office integration, freeform canvas | Cluttered UI, sync issues | Free with Office |
| ClickUp | All-in-one PM, customizable | Overwhelming features | Free / $7/mo |

## Market Gaps & Opportunities
- Collaborative knowledge graphs
- AI-powered content generation
- Offline-first mobile experience

## Strategic Recommendations for Notion
1. Launch native collaboration in local-first mode
2. Integrate AI knowledge assistant
3. Build bidirectional linking with visual graph
4. Develop offline-first mobile apps
5. Create enterprise admin controls

## Threat Assessment
- Obsidian: Medium
- Roam Research: Low
- Evernote: Low
- OneNote: Medium
- ClickUp: High"""
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid company."""
        input = AgentInput(query="Notion")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty company."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_map_input_to_state(self, agent):
        """Test mapping input to state."""
        input = AgentInput(
            query="Notion",
            context={"industry": "productivity software"}
        )
        state = agent.map_input_to_state(input)

        assert state["company"] == "Notion"
        assert state["industry"] == "productivity software"
        assert state["competitors"] == []
        assert state["final_report"] == ""

    def test_map_input_to_state_defaults(self, agent):
        """Test default industry."""
        input = AgentInput(query="Test Company")
        state = agent.map_input_to_state(input)

        assert state["company"] == "Test Company"
        assert state["industry"] == "software"

    def test_map_state_to_output(self, agent):
        """Test mapping state to AgentOutput."""
        state = {
            "final_report": "Competitive analysis report here",
            "competitors": ["Obsidian", "Roam", "Evernote"],
            "company": "Notion",
            "industry": "productivity software"
        }
        output = agent.map_state_to_output(state)

        assert output.success is True
        assert "Obsidian" in output.result
        assert "Roam" in output.result
        assert output.metadata["company"] == "Notion"
        assert output.metadata["competitors"] == ["Obsidian", "Roam", "Evernote"]

    def test_map_state_to_output_empty(self, agent):
        """Test mapping empty result."""
        state = {"final_report": "", "competitors": []}
        output = agent.map_state_to_output(state)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(
            query="Notion",
            context={"industry": "productivity software"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Notion" in output.result or "competitor" in output.result.lower()


class TestCompetitiveAnalysisAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.competitive_analysis_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.competitive_analysis_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Competitive analysis report",
            success=True,
            metadata={"company": "Notion", "competitors": ["Obsidian", "Roam"]},
            tokens_used=800,
            latency_ms=5000,
        )
        d = output.to_dict()

        assert d["result"] == "Competitive analysis report"
        assert d["success"] is True
        assert d["metadata"]["company"] == "Notion"
        assert d["tokens_used"] == 800
        assert d["latency_ms"] == 5000


# Integration tests (require real API keys)
@pytest.mark.integration
class TestCompetitiveAnalysisAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_analysis(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")