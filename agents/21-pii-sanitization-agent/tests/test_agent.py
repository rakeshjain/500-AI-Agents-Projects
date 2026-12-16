"""
Unit tests for PII Sanitization Agent.

Uses mocking to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestPIISanitizationAgent:
    """Tests for PIISanitizationAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked sanitize function."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.pii_sanitization_agent import PIISanitizationAgent, sanitize

        agent = PIISanitizationAgent()
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid text."""
        input = AgentInput(query="Call me at 555-123-4567")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty text."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_supported_contexts(self):
        """Test supported contexts list."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.pii_sanitization_agent import SUPPORTED_CONTEXTS

        assert "general" in SUPPORTED_CONTEXTS
        assert "financial" in SUPPORTED_CONTEXTS
        assert "legal" in SUPPORTED_CONTEXTS
        assert "medical" in SUPPORTED_CONTEXTS
        assert "code" in SUPPORTED_CONTEXTS

    @patch('agents.pii_sanitization_agent.requests.post')
    def test_sanitize_success(self, mock_post, agent):
        """Test successful sanitization."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "status": "success",
            "risk_category": "LOW",
            "sanitized_content": "Hi, I'm [REDACTED]. My email is [REDACTED] and my phone is [REDACTED].",
            "tx_hash": "TRIAL",
            "context": "general"
        }
        mock_post.return_value = mock_response

        result = agent._sanitize("Hi, I'm John. My email is john@example.com", "general", "TRIAL")

        assert result["status"] == "success"
        assert result["risk_category"] == "LOW"
        assert "[REDACTED]" in result["sanitized_content"]

    @patch('agents.pii_sanitization_agent.requests.post')
    def test_sanitize_payment_required(self, mock_post, agent):
        """Test payment required response."""
        mock_response = MagicMock()
        mock_response.status_code = 402
        mock_response.json.return_value = {"error": "Payment required"}
        mock_post.return_value = mock_response

        result = agent._sanitize("Test text", "general", "TRIAL")

        assert result["status"] == "payment_required"
        assert result["risk_category"] == "CRITICAL"
        assert "REDACTED" in result["sanitized_content"]

    @patch('agents.pii_sanitization_agent.requests.post')
    def test_sanitize_transport_error(self, mock_post, agent):
        """Test transport error handling (fail closed)."""
        import requests
        mock_post.side_effect = requests.RequestException("Connection failed")

        result = agent._sanitize("Test text", "general", "TRIAL")

        assert result["status"] == "error"
        assert result["risk_category"] == "CRITICAL"
        assert "REDACTED" in result["sanitized_content"]
        assert "unreachable" in result["sanitized_content"]

    @patch('agents.pii_sanitization_agent.requests.post')
    def test_sanitize_unexpected_status(self, mock_post, agent):
        """Test unexpected HTTP status handling."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal server error"
        mock_post.return_value = mock_response

        result = agent._sanitize("Test text", "general", "TRIAL")

        assert result["status"] == "error"
        assert result["risk_category"] == "CRITICAL"
        assert "REDACTED" in result["sanitized_content"]

    def test_map_input_to_runnable(self, agent):
        """Test mapping input to runnable input."""
        input = AgentInput(
            query="Test text with email john@example.com",
            context={"context": "general", "tx_hash": "TRIAL"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["text"] == "Test text with email john@example.com"
        assert runnable_input["context"] == "general"
        assert runnable_input["tx_hash"] == "TRIAL"

    def test_map_input_to_runnable_defaults(self, agent):
        """Test default values for missing context."""
        input = AgentInput(query="Test text")
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["text"] == "Test text"
        assert runnable_input["context"] == "general"
        assert runnable_input["tx_hash"] == "TRIAL"

    def test_map_result_to_output_success(self, agent):
        """Test mapping success result to AgentOutput."""
        result = {
            "status": "success",
            "risk_category": "LOW",
            "sanitized_content": "Sanitized text"
        }
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "success" in output.result

    def test_map_result_to_output_failure(self, agent):
        """Test mapping failure result to AgentOutput."""
        result = {
            "status": "error",
            "risk_category": "CRITICAL",
            "sanitized_content": "[REDACTED]"
        }
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert "REDACTED" in output.result

    def test_map_result_to_output_string(self, agent):
        """Test mapping string result."""
        result = "Plain text result"
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Plain text result" in output.result

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        with patch('agents.pii_sanitization_agent.sanitize') as mock_sanitize:
            mock_sanitize.return_value = {
                "status": "success",
                "risk_category": "LOW",
                "sanitized_content": "Sanitized text"
            }

            input = AgentInput(
                query="Test text with email john@example.com",
                context={"context": "general", "tx_hash": "TRIAL"}
            )
            output = agent.execute(input)

            assert_valid_agent_output(output)
            assert output.success is True


class TestPIISanitizationAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.pii_sanitization_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.pii_sanitization_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names
        assert "contexts" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Sanitized text",
            success=True,
            metadata={"type": "pii-sanitization"},
            tokens_used=100,
            latency_ms=500,
        )
        d = output.to_dict()

        assert d["result"] == "Sanitized text"
        assert d["success"] is True
        assert d["metadata"]["type"] == "pii-sanitization"
        assert d["tokens_used"] == 100
        assert d["latency_ms"] == 500


# Integration tests (require real API keys)
@pytest.mark.integration
class TestPIISanitizationAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_sanitize(self):
        """Test with real TrustBoost API."""
        pytest.skip("Requires real API keys")