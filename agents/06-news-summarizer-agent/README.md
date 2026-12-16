# News Summarizer Agent

A LangChain agent that fetches news articles and produces structured summaries with key insights.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐ Beginner

---

## What it does

1. Fetches news articles from NewsAPI (or uses mock data if no API key)
2. Produces structured news briefing with:
   - Top Story
   - Key Themes (3 bullet points)
   - What to Watch
   - Quick Headlines list

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys (NEWS_API_KEY for real news)

# Summarize news on a topic
python agent.py --topic "artificial intelligence"

# Custom article count
python agent.py --topic "climate change" --count 10

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --topic "AI"

# JSON output
python agent.py --topic "technology" --json
```

---

## Configuration

| Env Var | Required | Default | Description |
|---------|----------|---------|-------------|
| `NEWS_API_KEY` | No | - | NewsAPI.org API key (optional, uses mock data if not set) |
| `AGENT_PROVIDER` | No | `openai` | LLM provider: `openai`, `anthropic`, `google`, `ollama` |
| `AGENT_OPENAI_API_KEY` | If OpenAI | - | OpenAI API key |
| `AGENT_ANTHROPIC_API_KEY` | If Anthropic | - | Anthropic API key |
| `AGENT_GOOGLE_API_KEY` | If Google | - | Google API key |
| `AGENT_OLLAMA_BASE_URL` | If Ollama | `http://localhost:11434` | Ollama server URL |
| `AGENT_DEFAULT_MODEL` | No | `gpt-4o-mini` | Default model name |
| `AGENT_TEMPERATURE` | No | `0.0` | Sampling temperature |
| `AGENT_LOG_LEVEL` | No | `INFO` | Log level |

---

## CLI Reference

```bash
python agent.py --help
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--topic` | | News topic to search (default: artificial intelligence) |
| `--count` | | Number of articles to fetch (default: 5) |
| `--model` | `-m` | LLM model to use |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |

### Examples

```bash
# Default topic
python agent.py

# Custom topic
python agent.py --topic "artificial intelligence"

# More articles
python agent.py --topic "climate change" --count 10

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --topic "technology"
```

---

## Sample Output

```
$ python agent.py --topic "artificial intelligence"

============================================================
NEWS BRIEFING: ARTIFICIAL INTELLIGENCE
============================================================
## Top Story
Major AI breakthrough announced by leading research lab...

## Key Themes
- **Foundation models** continue to scale with improved reasoning
- **Regulation** accelerating globally with EU AI Act implementation
- **Enterprise adoption** surging as ROI becomes measurable

## What to Watch
- Upcoming GPT-5 / Claude 4 releases
- AI safety summit outcomes
- Open-source model parity progress

## Quick Headlines
1. Major development in artificial intelligence
2. Artificial Intelligence industry sees rapid growth
3. Experts weigh in on artificial intelligence challenges
```

---

## Architecture

```
Topic → [NewsAPI] → Articles → [LangChain Runnable] → LLM → Structured Briefing
```

### Components

| Component | Description |
|-----------|-------------|
| `fetch_news()` | Retrieves articles from NewsAPI or mock data |
| `summarize_news()` | LangChain Runnable that synthesizes briefing |
| `SYSTEM_PROMPT` | News analyst persona with 4-section output format |

---

## Extending

### Add Custom News Source

```python
class CustomNewsAgent(NewsSummarizerAgent):
    def fetch_news(self, topic: str, count: int) -> list[dict]:
        # Add RSS, Reddit, Hacker News, etc.
        ...
```

### Custom Briefing Format

Override `SYSTEM_PROMPT`:

```python
CUSTOM_PROMPT = """Create briefing with:
1) Executive Summary
2) Market Impact
3) Technical Deep Dive
4) Regulatory Updates
"""
```

### Add Filtering

```python
def fetch_news(self, topic: str, count: int) -> list[dict]:
    articles = super().fetch_news(topic, count * 2)
    # Filter by date, source credibility, etc.
    return filtered[:count]
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --topic "test" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Topic length limited (default 100k chars)
- **API key optional**: Works with mock data if no NewsAPI key
- **Timeout**: 10-second timeout on NewsAPI requests
- **No PII processing**: Only public news content