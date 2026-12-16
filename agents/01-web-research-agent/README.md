# Web Research Agent

A LangGraph agent that searches the web for any topic and synthesizes a structured research report.

**Framework**: LangGraph  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Search**: Tavily  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. Takes a research query
2. Searches the web using Tavily (5 results)
3. Synthesizes findings into a structured report with Summary, Key Findings, and Sources

---

## Quick Start

```bash
# Install base dependencies + agent-specific
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Run with default query
python agent.py

# Custom query
python agent.py --query "latest advances in quantum computing"

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-haiku-20241022 --query "AI safety research"

# JSON output for scripting
python agent.py --query "test" --json
```

---

## Configuration

| Env Var | Required | Default | Description |
|---------|----------|---------|-------------|
| `TAVILY_API_KEY` | Yes | - | Tavily Search API key |
| `AGENT_PROVIDER` | No | `openai` | LLM provider: `openai`, `anthropic`, `google`, `ollama` |
| `AGENT_OPENAI_API_KEY` | If OpenAI | - | OpenAI API key |
| `AGENT_ANTHROPIC_API_KEY` | If Anthropic | - | Anthropic API key |
| `AGENT_GOOGLE_API_KEY` | If Google | - | Google API key |
| `AGENT_OLLAMA_BASE_URL` | If Ollama | `http://localhost:11434` | Ollama server URL |
| `AGENT_DEFAULT_MODEL` | No | `gpt-4o-mini` | Default model name |
| `AGENT_TEMPERATURE` | No | `0.0` | Sampling temperature (0.0-2.0) |
| `AGENT_MAX_TOKENS` | No | `4096` | Max tokens per response |
| `AGENT_LOG_LEVEL` | No | `INFO` | Log level: DEBUG, INFO, WARNING, ERROR |
| `AGENT_ENABLE_TELEMETRY` | No | `false` | Enable OpenTelemetry tracing |

---

## CLI Reference

```bash
python agent.py --help
```

```
Usage: agent.py [OPTIONS] [QUERY]

  Web Research Agent - Searches the web for a topic and synthesizes a structured research report

Arguments:
  [QUERY]  Research query

Options:
  -m, --model TEXT        LLM model to use [default: gpt-4o-mini]
  -t, --temperature FLOAT Sampling temperature (0.0-2.0) [default: 0.0]
  -p, --provider TEXT     LLM provider [default: openai]
  -v, --verbose           Enable verbose output
  -j, --json              Output result as JSON
  -c, --config PATH       Path to config file (YAML/JSON)
  --info                  Show agent information
  --config                Show current configuration
  --help                  Show this message and exit
```

### Examples

```bash
# Basic usage
python agent.py --query "latest AI agent frameworks 2024"

# Different provider/model
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --query "AI safety"

# Verbose with JSON output
python agent.py --query "quantum computing" --verbose --json

# Show agent info
python agent.py --info

# Show config
python agent.py --config
```

---

## Sample Output

```
🔍 Researching: latest advances in AI agents 2024

============================================================
📄 RESEARCH REPORT
============================================================
## Summary
AI agents have seen significant advances in 2024, with major improvements
in reasoning, tool use, and multi-agent collaboration...

## Key Findings
- LangGraph and CrewAI have emerged as leading frameworks for production agents
- OpenAI's GPT-4o enables real-time multimodal agent interactions
- Multi-agent orchestration patterns are maturing rapidly

## Sources
- https://example.com/ai-agents-2024
- https://example.com/langgraph-guide
```

---

## Architecture

```
User Query → [Search Node] → Tavily Web Search → [Synthesize Node] → LLM → Report
```

### Graph Nodes

| Node | Description |
|------|-------------|
| `search` | Invokes Tavily Search API with query, returns top 5 results |
| `synthesize` | Uses LLM to synthesize results into structured report |

### State Schema

```python
class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]  # Conversation history
    query: str                                # Research query
    search_results: list[dict]                # Tavily search results
    report: str                               # Final synthesized report
```

---

## Extending

### Add Custom Search Parameters

```python
class CustomWebResearchAgent(WebResearchAgent):
    def _get_tavily_tool(self):
        return TavilySearch(
            max_results=10,
            search_depth="advanced",
            include_domains=["arxiv.org", "github.com"],
        )
```

### Custom Report Format

Override `synthesize_report` in the graph builder:

```python
def synthesize_report(state: ResearchState) -> ResearchState:
    llm = get_llm(self.config, temperature=0)
    # Custom prompt for different output format
    ...
```

### Add Caching

```python
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_search(query: str) -> list[dict]:
    return TavilySearch(max_results=5).invoke(query)
```

---

## Testing

```bash
# Run unit tests (when available)
pytest tests/

# Smoke test
python agent.py --help
python agent.py --query "test query" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output instead of raw data
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Query length limited (default 100k chars)
- **No secrets in code**: All credentials via environment variables