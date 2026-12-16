"""
Unit tests for Meeting Notes Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
import tempfile
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestMeetingNotesAgent:
    """Tests for MeetingNotesAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.meeting_notes_agent import MeetingNotesAgent

        agent = MeetingNotesAgent()
        mock_llm = MockLLM(responses=[
            json.dumps({
                "meeting_title": "Q4 Product Roadmap Meeting",
                "date": "2024-11-03",
                "participants": ["Sarah", "John", "Mike", "Lisa"],
                "duration_estimate": "45 minutes",
                "summary": "Team discussed Q4 product roadmap and feature freeze date.",
                "key_decisions": [
                    "Feature freeze set for November 15th",
                    "Social login feature cut from Q4 release"
                ],
                "action_items": [
                    {"task": "Escalate PaymentCo API docs", "owner": "John", "due": "End of today"},
                    {"task": "Complete payment integration", "owner": "Lisa", "due": "November 10th"}
                ],
                "discussion_topics": ["Q4 roadmap", "Payment integration", "Feature freeze"],
                "blockers": ["PaymentCo API documentation not received"],
                "next_meeting": "November 10th",
                "follow_up_questions": []
            })
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid transcript."""
        input = AgentInput(query="Sarah: Hello\nJohn: Hi there")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty transcript."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_parse_json_response_clean(self):
        """Test parsing clean JSON response."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.meeting_notes_agent import parse_json_response

        text = '{"meeting_title": "Test", "participants": ["A", "B"]}'
        result = parse_json_response(text)
        assert result["meeting_title"] == "Test"
        assert result["participants"] == ["A", "B"]

    def test_parse_json_response_markdown(self):
        """Test parsing JSON wrapped in markdown code block."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.meeting_notes_agent import parse_json_response

        text = '```json\n{"meeting_title": "Test"}\n```'
        result = parse_json_response(text)
        assert result["meeting_title"] == "Test"

    def test_parse_json_response_embedded(self):
        """Test parsing JSON embedded in text."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.meeting_notes_agent import parse_json_response

        text = 'Here is the result: {"meeting_title": "Test"} end.'
        result = parse_json_response(text)
        assert result["meeting_title"] == "Test"

    def test_format_notes(self):
        """Test formatting notes to markdown."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.meeting_notes_agent import format_notes

        notes = {
            "meeting_title": "Test Meeting",
            "date": "2024-11-03",
            "participants": ["Alice", "Bob"],
            "duration_estimate": "30 minutes",
            "summary": "Test summary",
            "key_decisions": ["Decision 1", "Decision 2"],
            "action_items": [
                {"task": "Task 1", "owner": "Alice", "due": "Tomorrow"},
                {"task": "Task 2", "owner": "Bob", "due": "Next week"}
            ],
            "blockers": ["Blocker 1"],
            "next_meeting": "Next Monday"
        }
        formatted = format_notes(notes)

        assert "# Test Meeting" in formatted
        assert "Alice" in formatted
        assert "Bob" in formatted
        assert "## Summary" in formatted
        assert "## Key Decisions" in formatted
        assert "## Action Items" in formatted
        assert "Task 1" in formatted
        assert "## Blockers" in formatted
        assert "Next Meeting" in formatted

    def test_map_input_to_runnable_direct(self, agent):
        """Test mapping direct transcript text."""
        input = AgentInput(query="Sarah: Hello\nJohn: Hi there")
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["transcript"] == "Sarah: Hello\nJohn: Hi there"

    @patch('builtins.open', new_callable=MagicMock)
    def test_map_input_to_runnable_file(self, mock_open, agent):
        """Test mapping file path to transcript."""
        mock_open.return_value.__enter__.return_value.read.return_value = "Sarah: Hello\nJohn: Hi there"

        input = AgentInput(query="meeting.txt")
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["transcript"] == "Sarah: Hello\nJohn: Hi there"

    def test_map_result_to_output(self, agent):
        """Test mapping result to AgentOutput."""
        result = {
            "meeting_title": "Test Meeting",
            "date": "2024-11-03",
            "participants": ["Alice", "Bob"],
            "duration_estimate": "30 minutes",
            "summary": "Test summary",
            "key_decisions": ["Decision 1"],
            "action_items": [{"task": "Task 1", "owner": "Alice", "due": "Tomorrow"}],
            "blockers": ["Blocker 1"],
            "next_meeting": "Next Monday"
        }
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "# Test Meeting" in output.result
        assert "Alice" in output.result
        assert "Bob" in output.result
        assert "## Summary" in output.result
        assert "## Key Decisions" in output.result
        assert "## Action Items" in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(query="Sarah: Hello\nJohn: Hi there")
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "MEETING NOTES" in output.result or "meeting_title" in output.metadata


class TestMeetingNotesAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.meeting_notes_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.meeting_notes_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Meeting notes",
            success=True,
            metadata={"meeting_title": "Test", "participants": ["A", "B"], "action_items_count": 2},
            tokens_used=150,
            latency_ms=300,
        )
        d = output.to_dict()

        assert d["result"] == "Meeting notes"
        assert d["success"] is True
        assert d["metadata"]["meeting_title"] == "Test"
        assert d["tokens_used"] == 150
        assert d["latency_ms"] == 300


# Integration tests (require real API keys)
@pytest.mark.integration
class TestMeetingNotesAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_transcript(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")