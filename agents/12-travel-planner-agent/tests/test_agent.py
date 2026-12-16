"""
Unit tests for Travel Planner Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestTravelPlannerAgent:
    """Tests for TravelPlannerAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.travel_planner_agent import TravelPlannerAgent

        agent = TravelPlannerAgent()
        mock_llm = MockLLM(responses=[
            """## Destination Research: Tokyo, Japan

**Best Time to Visit:** March-May (cherry blossoms) or Oct-Nov (autumn foliage)
**Neighborhoods:** Shinjuku (nightlife), Shibuya (shopping), Asakusa (traditional)
**Must-See:** Senso-ji Temple, Tsukiji Fish Market, Meiji Shrine, TeamLab Borderless

## 5-Day Itinerary

### Day 1: Arrival & Shinjuku
- **Morning:** Arrive, check into hotel in Shinjuku
- **Afternoon:** Explore Omoide Yokocho, Tokyo Metropolitan Government Observatory
- **Evening:** Dinner at Omoide Yokocho (yakitori), Golden Gai bars

### Day 2: Traditional Tokyo
- **Morning:** Senso-ji Temple, Asakusa shopping street
- **Afternoon:** Ueno Park, Ameya-Yokocho Market
- **Evening:** Izakaya in Ueno

## Budget Breakdown (5 days, $2000)

| Category | Estimated Cost | Daily Avg |
|----------|----------------|-----------|
| Flights | $800 | - |
| Accommodation (4 nights) | $600 | $150 |
| Food | $300 | $60 |
| Activities | $150 | $30 |
| Transport | $100 | $20 |
| **Total** | **$1,950** | **$390/day** |"""
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid destination."""
        input = AgentInput(query="Tokyo, Japan")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty destination."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_map_input_to_kickoff(self, agent):
        """Test mapping input to crew kickoff arguments."""
        input = AgentInput(
            query="Tokyo, Japan",
            context={"days": 5, "budget": 2000, "interests": "food, culture"}
        )
        kickoff = agent.map_input_to_kickoff(input)

        assert kickoff["destination"] == "Tokyo, Japan"
        assert kickoff["days"] == 5
        assert kickoff["budget"] == 2000
        assert kickoff["interests"] == "food, culture"

    def test_map_input_to_kickoff_defaults(self, agent):
        """Test default values for missing context."""
        input = AgentInput(query="Paris, France")
        kickoff = agent.map_input_to_kickoff(input)

        assert kickoff["destination"] == "Paris, France"
        assert kickoff["days"] == 7
        assert kickoff["budget"] == 3000
        assert kickoff["interests"] == "food, culture, history"

    def test_map_result_to_output(self, agent):
        """Test mapping crew result to AgentOutput."""
        result = "Full itinerary with research, planning, and budget"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Full itinerary" in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = ""
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(
            query="Tokyo, Japan",
            context={"days": 5, "budget": 2000, "interests": "food, culture"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Tokyo" in output.result or "itinerary" in output.result.lower()


class TestTravelPlannerAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.travel_planner_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.travel_planner_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Travel itinerary",
            success=True,
            metadata={"destination": "Tokyo, Japan"},
            tokens_used=500,
            latency_ms=1500,
        )
        d = output.to_dict()

        assert d["result"] == "Travel itinerary"
        assert d["success"] is True
        assert d["metadata"]["destination"] == "Tokyo, Japan"
        assert d["tokens_used"] == 500
        assert d["latency_ms"] == 1500


# Integration tests (require real API keys)
@pytest.mark.integration
class TestTravelPlannerAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_itinerary(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")