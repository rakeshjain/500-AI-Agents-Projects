"""
Unit tests for GitHub Issue Triager.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestGitHubIssueTriager:
    """Tests for GitHubIssueTriager."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.github_issue_triager import GitHubIssueTriager, parse_json_response

        agent = GitHubIssueTriager()
        mock_llm = MockLLM(responses=[
            json.dumps({
                "severity": "high",
                "category": "bug",
                "priority_score": 8,
                "labels": ["bug", "frontend", "mobile"],
                "summary": "Login fails on iOS Safari",
                "reproduction_clear": True,
                "assignee_type": "frontend",
                "needs_more_info": False,
                "triage_notes": "Browser compatibility issue affecting login."
            })
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid title."""
        input = AgentInput(query="Login bug")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty title."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_parse_json_response_clean(self):
        """Test parsing clean JSON response."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.github_issue_triager import parse_json_response

        text = '{"severity": "high", "category": "bug"}'
        result = parse_json_response(text)
        assert result["severity"] == "high"
        assert result["category"] == "bug"

    def test_parse_json_response_markdown(self):
        """Test parsing JSON wrapped in markdown code block."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.github_issue_triager import parse_json_response

        text = '```json\n{"severity": "high"}\n```'
        result = parse_json_response(text)
        assert result["severity"] == "high"

    def test_parse_json_response_embedded(self):
        """Test parsing JSON embedded in text."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.github_issue_triager import parse_json_response

        text = 'Here is the result: {"severity": "high"} end.'
        result = parse_json_response(text)
        assert result["severity"] == "high"

    def test_map_input_to_state_direct(self, agent):
        """Test mapping direct input to state."""
        input = AgentInput(
            query="Login fails",
            context={"body": "Cannot login on Safari", "labels": ["bug"]}
        )
        state = agent.map_input_to_state(input)

        assert state["title"] == "Login fails"
        assert state["body"] == "Cannot login on Safari"
        assert state["labels"] == ["bug"]
        assert state["triage_result"] == {}

    @patch('agents.github_issue_triager.requests.get')
    def test_fetch_github_issue(self, mock_get, agent):
        """Test fetching issue from GitHub API."""
        agent._github_token = "test-token"

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "title": "Test Issue",
            "body": "Test body",
            "labels": [{"name": "bug"}, {"name": "frontend"}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        title, body, labels = agent._fetch_github_issue("https://github.com/owner/repo/issues/123")

        assert title == "Test Issue"
        assert body == "Test body"
        assert labels == ["bug", "frontend"]
        mock_get.assert_called_once()

    def test_map_state_to_output(self, agent):
        """Test mapping triage result to AgentOutput."""
        state = {
            "triage_result": {
                "severity": "high",
                "category": "bug",
                "priority_score": 8,
                "labels": ["bug", "frontend"],
                "summary": "Login fails on Safari",
                "reproduction_clear": True,
                "assignee_type": "frontend",
                "needs_more_info": False,
                "triage_notes": "Browser compatibility issue."
            }
        }
        output = agent.map_state_to_output(state)

        assert output.success is True
        assert "HIGH" in output.result
        assert "bug" in output.result
        assert "frontend" in output.result
        assert output.metadata["severity"] == "high"

    def test_map_state_to_output_empty(self, agent):
        """Test mapping empty result."""
        state = {"triage_result": {}}
        output = agent.map_state_to_output(state)

        assert output.success is False
        assert output.error == "No triage result"

    def test_agent_execute_direct(self, agent):
        """Test full agent execution with direct input."""
        input = AgentInput(
            query="Login fails on Safari",
            context={"body": "Redirects to blank screen", "labels": ["bug"]}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "HIGH" in output.result or "high" in output.result.lower()


class TestGitHubIssueTriagerCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.github_issue_triager import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.github_issue_triager import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Triage result",
            success=True,
            metadata={"severity": "high", "category": "bug"},
            tokens_used=150,
            latency_ms=300,
        )
        d = output.to_dict()

        assert d["result"] == "Triage result"
        assert d["success"] is True
        assert d["metadata"]["severity"] == "high"
        assert d["tokens_used"] == 150
        assert d["latency_ms"] == 300


# Integration tests (require real API keys)
@pytest.mark.integration
class TestGitHubIssueTriagerIntegration:
    """Integration tests requiring real API keys."""

    def test_real_github_fetch(self):
        """Test with real GitHub API (requires GITHUB_TOKEN)."""
        pytest.skip("Requires GITHUB_TOKEN")

    def test_real_triage(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")