"""
Deterministic LLM mock for unit testing.

Provides a predictable mock that can be configured with canned responses
for testing agent logic without calling real APIs.
"""

from typing import Any
from unittest.mock import MagicMock
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.callbacks import CallbackManagerForLLMRun


class MockLLM(BaseChatModel):
    """
    Deterministic mock LLM for testing.

    Configure with a list of responses that will be returned in sequence.
    Supports both invoke() and ainvoke() methods.
    """

    responses: list[str] = []
    response_index: int = 0
    default_response: str = "Mock response"

    # Track calls for assertions
    call_history: list[dict[str, Any]] = []

    def __init__(
        self,
        responses: list[str] | None = None,
        default_response: str = "Mock response",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.responses = responses or []
        self.default_response = default_response
        self.response_index = 0
        self.call_history = []

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate a mock response."""
        # Record the call
        call_info = {
            "messages": messages,
            "stop": stop,
            "kwargs": kwargs,
        }
        self.call_history.append(call_info)

        # Get next response
        if self.response_index < len(self.responses):
            response_text = self.responses[self.response_index]
            self.response_index += 1
        else:
            response_text = self.default_response

        message = AIMessage(content=response_text)
        generation = ChatGeneration(message=message)
        return ChatResult(generations=[generation])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Async generate (delegates to sync)."""
        return self._generate(messages, stop, run_manager, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "mock"

    def reset(self) -> None:
        """Reset call history and response index."""
        self.response_index = 0
        self.call_history = []

    def set_responses(self, responses: list[str]) -> None:
        """Set new responses and reset index."""
        self.responses = responses
        self.response_index = 0

    def add_response(self, response: str) -> None:
        """Add a response to the queue."""
        self.responses.append(response)

    def get_last_call(self) -> dict[str, Any] | None:
        """Get the last call info."""
        return self.call_history[-1] if self.call_history else None

    def assert_called_with(self, expected_messages: list[BaseMessage]) -> None:
        """Assert the last call had specific messages."""
        last_call = self.get_last_call()
        assert last_call is not None, "LLM was not called"
        # Compare message content
        for i, (actual, expected) in enumerate(zip(last_call["messages"], expected_messages)):
            assert actual.content == expected.content, f"Message {i} content mismatch"


def create_mock_llm(responses: list[str] | None = None, **kwargs) -> MockLLM:
    """Factory function to create a MockLLM."""
    return MockLLM(responses=responses, **kwargs)


class StreamingMockLLM(MockLLM):
    """
    Mock LLM that supports streaming responses.

    Yields tokens one at a time for testing streaming behavior.
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        default_response: str = "Mock response",
        token_delay: float = 0.0,
        **kwargs,
    ):
        super().__init__(responses, default_response, **kwargs)
        self.token_delay = token_delay

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ):
        """Stream mock response token by token."""
        call_info = {
            "messages": messages,
            "stop": stop,
            "kwargs": kwargs,
        }
        self.call_history.append(call_info)

        if self.response_index < len(self.responses):
            response_text = self.responses[self.response_index]
            self.response_index += 1
        else:
            response_text = self.default_response

        # Yield tokens (split by whitespace for simplicity)
        import time
        for token in response_text.split():
            if self.token_delay:
                time.sleep(self.token_delay)
            yield token + " "

        # Yield final token if needed
        if not response_text.endswith(" "):
            yield ""


def create_mock_agent_output(
    result: str = "Test result",
    success: bool = True,
    error: str | None = None,
    metadata: dict | None = None,
    tokens_used: int | None = 100,
    latency_ms: int | None = 50,
) -> dict:
    """Create a mock AgentOutput dict for testing."""
    from datetime import datetime
    return {
        "result": result,
        "success": success,
        "error": error,
        "metadata": metadata or {},
        "tokens_used": tokens_used,
        "latency_ms": latency_ms,
        "timestamp": datetime.utcnow().isoformat(),
    }