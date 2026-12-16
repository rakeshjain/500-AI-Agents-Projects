"""
Unit tests for Job Application Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestJobApplicationAgent:
    """Tests for JobApplicationAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.job_application_agent import JobApplicationAgent

        agent = JobApplicationAgent()
        mock_llm = MockLLM(responses=[
            """## Job Analysis
**Key Requirements:** Python (5+ years), Distributed Systems, REST APIs, PostgreSQL, Redis, Kubernetes
**Culture Signals:** High-performance, technical excellence, mentorship, cross-functional collaboration
**Keywords to Mirror:** High-performance APIs, technical leadership, mentorship, cross-functional

## Cover Letter
Dear Hiring Team,

When I read about Stripe's API Platform team building infrastructure that powers millions of businesses, I knew I had to apply. Having spent 7 years building and scaling Python APIs—including an API platform handling 5M requests/day at DataCorp—I understand the unique challenges of high-throughput, low-latency systems.

At DataCorp, I led a team of 4 engineers to redesign our core API platform, reducing latency by 40% while increasing throughput 3x. This involved migrating from a monolithic Django architecture to a FastAPI-based microservices platform on Kubernetes, with PostgreSQL and Redis for data layer optimization. I've also mentored 3 junior engineers, establishing code review standards and technical onboarding processes that reduced onboarding time by 50%.

Stripe's mission to increase the GDP of the internet resonates deeply with my experience building developer-facing platforms. I'm excited to bring my expertise in high-performance Python APIs, distributed systems design, and technical mentorship to the API Platform team. I'd welcome the opportunity to discuss how my background aligns with your team's goals.

Thank you for your consideration.

---

## Top 5 Resume Bullets to Highlight
1. **Built API platform handling 5M requests/day** using FastAPI, Kubernetes, PostgreSQL, Redis — reduced latency 40%
2. **Led team of 4 engineers** through monolith-to-microservices migration on AWS/Kubernetes
3. **Reduced API latency by 40%** through async optimization, Redis caching, and query optimization
4. **Mentored 3 junior engineers** — established code review standards, reduced onboarding by 50%
5. **Designed REST APIs** handling millions of requests/day with 99.99% uptime

---

## Interview Questions

### Behavioral (5)
1. **Tell me about a time you had to make a difficult technical trade-off.**
2. **Describe a time you mentored a junior engineer who was struggling.**
3. **Tell me about a production incident you led the response for.**
4. **How do you handle disagreements with product managers on technical feasibility?**
5. **Describe a project where you had to learn a new technology quickly.**

### Technical (5)
1. **Design a rate-limiting system for a high-throughput API.**
2. **How would you optimize a slow PostgreSQL query in a high-traffic API?**
3. **Explain how you'd design a distributed cache invalidation strategy.**
4. **How do you ensure API backward compatibility during deployments?**
5. **Design a system to handle 10x traffic spike gracefully.**

---

## Salary Negotiation Range
**Estimated Range:** $180,000 - $240,000 base + equity
**Rationale:** Senior Python Engineer at fintech unicorn (Stripe), 7 years experience, team lead experience, Bay Area market"""
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid job description."""
        input = AgentInput(query="Senior Python Engineer at Stripe...")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty job description."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_map_input_to_kickoff(self, agent):
        """Test mapping input to crew kickoff arguments."""
        input = AgentInput(
            query="Senior Python Engineer at Stripe...",
            context={"candidate": "7 years Python, FastAPI..."}
        )
        kickoff = agent.map_input_to_kickoff(input)

        assert kickoff["job_desc"] == "Senior Python Engineer at Stripe..."
        assert kickoff["candidate_profile"] == "7 years Python, FastAPI..."

    def test_map_input_to_kickoff_defaults(self, agent):
        """Test default values for missing candidate."""
        input = AgentInput(query="Job description here")
        kickoff = agent.map_input_to_kickoff(input)

        assert kickoff["job_desc"] == "Job description here"
        assert kickoff["candidate_profile"] == ""

    def test_map_result_to_output(self, agent):
        """Test mapping crew result to AgentOutput."""
        result = "Cover letter content here..."
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Cover letter content" in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = ""
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(
            query="Senior Python Engineer at Stripe...",
            context={"candidate": "7 years Python, FastAPI..."}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Cover Letter" in output.result or "cover letter" in output.result.lower()


class TestJobApplicationAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.job_application_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.job_application_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Application package",
            success=True,
            metadata={"type": "job-application"},
            tokens_used=1000,
            latency_ms=5000,
        )
        d = output.to_dict()

        assert d["result"] == "Application package"
        assert d["success"] is True
        assert d["metadata"]["type"] == "job-application"
        assert d["tokens_used"] == 1000
        assert d["latency_ms"] == 5000


# Integration tests (require real API keys)
@pytest.mark.integration
class TestJobApplicationAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_application(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")