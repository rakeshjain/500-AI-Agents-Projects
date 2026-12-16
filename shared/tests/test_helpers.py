"""
Test assertion helpers for agent outputs.
"""

from typing import Any

from agent_core.base_agent import AgentOutput


def assert_valid_agent_output(output: AgentOutput | dict[str, Any]) -> None:
    """
    Assert that an AgentOutput has all required fields and valid types.

    Args:
        output: AgentOutput instance or dict
    """
    if isinstance(output, dict):
        output_dict = output
    else:
        output_dict = output.to_dict()

    # Required fields
    assert "result" in output_dict, "Missing 'result' field"
    assert "success" in output_dict, "Missing 'success' field"
    assert isinstance(output_dict["success"], bool), "'success' must be bool"

    if output_dict["success"]:
        assert output_dict["result"], "Successful output must have non-empty result"
        assert output_dict["error"] is None, "Successful output must not have error"
    else:
        assert output_dict["error"], "Failed output must have error message"
        assert output_dict["result"] == "", "Failed output must have empty result"

    # Optional fields with type checks
    if "metadata" in output_dict:
        assert isinstance(output_dict["metadata"], dict), "'metadata' must be dict"

    if "tokens_used" in output_dict and output_dict["tokens_used"] is not None:
        assert isinstance(output_dict["tokens_used"], int), "'tokens_used' must be int"
        assert output_dict["tokens_used"] >= 0, "'tokens_used' must be non-negative"

    if "latency_ms" in output_dict and output_dict["latency_ms"] is not None:
        assert isinstance(output_dict["latency_ms"], int), "'latency_ms' must be int"
        assert output_dict["latency_ms"] >= 0, "'latency_ms' must be non-negative"

    if "timestamp" in output_dict:
        assert output_dict["timestamp"], "'timestamp' must be non-empty"


def assert_agent_output(
    output: AgentOutput | dict[str, Any],
    expected_success: bool = True,
    expected_result_contains: str | None = None,
    expected_error_contains: str | None = None,
    min_tokens: int | None = None,
    max_latency_ms: int | None = None,
) -> None:
    """
    Assert agent output matches expectations.

    Args:
        output: AgentOutput or dict
        expected_success: Expected success status
        expected_result_contains: Substring that should be in result (if success)
        expected_error_contains: Substring that should be in error (if failure)
        min_tokens: Minimum tokens used
        max_latency_ms: Maximum latency in milliseconds
    """
    assert_valid_agent_output(output)

    if isinstance(output, dict):
        output_dict = output
    else:
        output_dict = output.to_dict()

    assert output_dict["success"] == expected_success, \
        f"Expected success={expected_success}, got {output_dict['success']}"

    if expected_success and expected_result_contains:
        assert expected_result_contains in output_dict["result"], \
            f"Result does not contain '{expected_result_contains}'"

    if not expected_success and expected_error_contains:
        assert expected_error_contains in output_dict["error"], \
            f"Error does not contain '{expected_error_contains}'"

    if min_tokens is not None:
        tokens = output_dict.get("tokens_used")
        assert tokens is not None and tokens >= min_tokens, \
            f"Expected at least {min_tokens} tokens, got {tokens}"

    if max_latency_ms is not None:
        latency = output_dict.get("latency_ms")
        assert latency is not None and latency <= max_latency_ms, \
            f"Expected latency <= {max_latency_ms}ms, got {latency}ms"


def assert_agent_runs(agent, query: str, **context) -> AgentOutput:
    """
    Run an agent and assert it produces valid output.

    Returns the output for further assertions.
    """
    from agent_core.base_agent import AgentInput
    input = AgentInput(query=query, context=context)
    output = agent.execute(input)
    assert_valid_agent_output(output)
    return output


def mock_agent_run(agent, mock_responses: list[str]) -> AgentOutput:
    """
    Run an agent with a mocked LLM.

    Replaces the agent's LLM with a MockLLM, runs the agent,
    and restores the original LLM.
    """
    from shared.tests.mock_llm import MockLLM

    from agent_core.base_agent import AgentInput

    # Store original LLM getter if exists
    original_get_llm = getattr(agent, "get_llm", None)

    # Create mock
    mock_llm = MockLLM(responses=mock_responses)

    # Patch the agent
    if hasattr(agent, "get_llm"):
        agent.get_llm = lambda: mock_llm
    elif hasattr(agent, "_llm"):
        agent._llm = mock_llm
    else:
        # Try to find and replace any LLM attribute
        for attr_name in dir(agent):
            attr = getattr(agent, attr_name)
            if hasattr(attr, "_llm_type"):  # LangChain LLM
                setattr(agent, attr_name, mock_llm)
                break

    try:
        input = AgentInput(query="test query")
        return agent.execute(input)
    finally:
        # Restore
        if original_get_llm:
            agent.get_llm = original_get_llm


class AgentTestCase:
    """
    Base test case class for agent testing.

    Provides common setup and helper methods.
    """

    agent_class = None
    agent_config = None

    def setUp(self):
        """Set up test fixtures."""
        if self.agent_class is None:
            raise NotImplementedError("agent_class must be set")
        self.agent = self.agent_class(config=self.agent_config)

    def tearDown(self):
        """Clean up after tests."""
        pass

    def run_agent(self, query: str, **context) -> AgentOutput:
        """Run the agent with a query."""
        from agent_core.base_agent import AgentInput
        input = AgentInput(query=query, context=context)
        return self.agent.execute(input)

    def assert_success(self, query: str, expected_contains: str | None = None, **context):
        """Assert agent succeeds with query."""
        output = self.run_agent(query, **context)
        assert_agent_output(output, expected_success=True, expected_result_contains=expected_contains)
        return output

    def assert_failure(self, query: str, expected_error_contains: str | None = None, **context):
        """Assert agent fails with query."""
        output = self.run_agent(query, **context)
        assert_agent_output(output, expected_success=False, expected_error_contains=expected_error_contains)
        return output
