"""
Common test fixtures and sample data for agent testing.
"""

from datetime import datetime
from typing import Any

from agent_core.base_agent import AgentInput, AgentOutput

# Sample queries for different agent types
SAMPLE_QUERIES = {
    "web_research": [
        "latest advances in AI agents 2024",
        "quantum computing applications in finance",
        "best practices for RAG pipeline optimization",
    ],
    "code_review": [
        "def divide(a, b): return a / b",
        "import os; os.system('rm -rf /')",
        "class User: def __init__(self, name): self.name = name",
    ],
    "pdf_qa": [
        "What is the main conclusion of the document?",
        "Summarize the methodology section",
        "What are the key findings?",
    ],
    "sql_query": [
        "How many customers are from USA?",
        "What is the total revenue by product category?",
        "Show me the top 5 customers by order value",
    ],
    "email_drafting": [
        "Follow up on the proposal sent last week",
        "Decline a meeting request politely",
        "Request a code review from the team",
    ],
    "news_summarizer": [
        "Summarize today's tech news",
        "What happened in AI this week?",
        "Key takeaways from the earnings reports",
    ],
    "general": [
        "Hello, how are you?",
        "Explain quantum computing in simple terms",
        "Write a haiku about Python",
    ],
}


# Sample contexts for testing
SAMPLE_CONTEXTS: dict[str, dict[str, Any]] = {
    "empty": {},
    "with_metadata": {
        "user_id": "test-user-123",
        "session_id": "session-456",
        "request_id": "req-789",
    },
    "with_config": {
        "model": "gpt-4o-mini",
        "temperature": 0.0,
        "max_tokens": 1000,
    },
    "conversation": {
        "history": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there! How can I help?"},
        ],
        "conversation_mode": True,
    },
    "file_context": {
        "file_path": "/path/to/file.py",
        "language": "python",
    },
    "rag_context": {
        "use_chat": True,
        "top_k": 5,
        "filters": {"category": "technical"},
    },
}


# Sample AgentInput objects
def create_sample_input(
    query: str = "test query",
    context: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> AgentInput:
    """Create a sample AgentInput for testing."""
    return AgentInput(
        query=query,
        context=context or {},
        metadata=metadata or {},
    )


# Sample AgentOutput objects
def create_sample_output(
    result: str = "Sample result",
    success: bool = True,
    error: str | None = None,
    metadata: dict[str, Any] | None = None,
    tokens_used: int = 150,
    latency_ms: int = 200,
) -> AgentOutput:
    """Create a sample AgentOutput for testing."""
    return AgentOutput(
        result=result if success else "",
        success=success,
        error=error,
        metadata=metadata or {},
        tokens_used=tokens_used,
        latency_ms=latency_ms,
        timestamp=datetime.utcnow(),
    )


# Expected output patterns for validation
EXPECTED_PATTERNS = {
    "web_research": {
        "required_sections": ["Summary", "Key Findings", "Sources"],
        "min_length": 100,
    },
    "code_review": {
        "required_sections": ["Bugs", "Security", "Performance", "Style", "Improvements"],
        "min_length": 50,
    },
    "pdf_qa": {
        "required_keywords": ["answer", "source", "document"],
        "min_length": 20,
    },
    "sql_query": {
        "required_keywords": ["query", "result", "table"],
        "min_length": 10,
    },
}


# Test data for validation
VALIDATION_TEST_CASES = [
    # (input_query, context, expected_valid, expected_errors)
    ("Valid query", {}, True, []),
    ("", {}, False, ["query cannot be empty"]),
    ("   ", {}, False, ["query cannot be empty"]),
    ("a" * 100001, {}, False, ["at most 100000 characters"]),
    ("Normal query", {"key": "value"}, True, []),
    ("Query", {"nested": {"deep": "value"}}, True, []),
]


# Mock LLM responses for common scenarios
MOCK_LLM_RESPONSES = {
    "web_research": """## Summary
AI agents have advanced significantly in 2024.

## Key Findings
- LangGraph and CrewAI are leading frameworks
- Multi-agent collaboration is maturing
- Local LLMs are becoming viable for agents

## Sources
- https://example.com/ai-agents-2024
- https://example.com/langgraph-guide""",

    "code_review": """## Overall: 🟡 Needs Work

### 1. Bugs & Correctness
- Division by zero not handled

### 2. Security Issues
- No input validation

### 3. Performance
- No caching for repeated calls

### 4. Code Style
- Missing type hints
- Function name could be more descriptive

### 5. Improvements
- Add type hints: def divide(a: float, b: float) -> float
- Raise ValueError for b == 0""",

    "pdf_qa": "The document discusses the impact of AI on healthcare, focusing on diagnostic accuracy improvements and cost reduction.",

    "sql_query": "SELECT COUNT(*) FROM customers WHERE country = 'USA'; -- Result: 2 customers",

    "email_drafting": """Subject: Follow-up on Q3 Proposal

Hi [Name],

I wanted to follow up on the proposal I sent last week regarding our Q3 collaboration. I'm excited about the potential to work together and would love to hear your thoughts.

Please let me know if you have any questions or need additional information.

Best regards,
[Your Name]""",

    "news_summarizer": """## Top Tech News This Week

1. **AI Breakthrough**: New model achieves human-level reasoning
2. **Funding**: AI startup raises $100M Series B
3. **Regulation**: EU AI Act enters final phase

## Key Takeaways
- Rapid progress in reasoning capabilities
- Investment continues to flow into AI
- Regulatory landscape evolving quickly""",
}


# Performance benchmarks (for reference)
PERFORMANCE_BENCHMARKS = {
    "web_research": {"max_latency_ms": 10000, "max_tokens": 2000},
    "code_review": {"max_latency_ms": 5000, "max_tokens": 1500},
    "pdf_qa": {"max_latency_ms": 8000, "max_tokens": 1000},
    "sql_query": {"max_latency_ms": 3000, "max_tokens": 500},
    "email_drafting": {"max_latency_ms": 3000, "max_tokens": 800},
    "news_summarizer": {"max_latency_ms": 5000, "max_tokens": 1000},
}


# Environment variable test configurations
TEST_ENV_CONFIGS = {
    "openai": {
        "AGENT_PROVIDER": "openai",
        "AGENT_OPENAI_API_KEY": "sk-test-key-for-testing-only",
        "AGENT_DEFAULT_MODEL": "gpt-4o-mini",
    },
    "anthropic": {
        "AGENT_PROVIDER": "anthropic",
        "AGENT_ANTHROPIC_API_KEY": "sk-ant-test-key-for-testing-only",
        "AGENT_DEFAULT_MODEL": "claude-3-5-haiku-20241022",
    },
    "ollama": {
        "AGENT_PROVIDER": "ollama",
        "AGENT_OLLAMA_BASE_URL": "http://localhost:11434",
        "AGENT_DEFAULT_MODEL": "llama3.1",
    },
}
