# Stock Research Agent

A LangChain agent that provides comprehensive stock analysis using Yahoo Finance data and AI-powered investment summaries.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐ Beginner

---

## What it does

1. Fetches real-time stock data from Yahoo Finance (yfinance)
2. Retrieves key metrics: price, market cap, P/E ratios, financials, analyst ratings
3. Generates AI-powered investment analysis with:
   - Investment Thesis
   - Key Strengths (3 bullets)
   - Key Risks (3 bullets)
   - Valuation Assessment
   - Verdict (Buy/Hold/Sell with reasoning)

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Research a stock
python agent.py --ticker AAPL

# Research with different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --ticker TSLA

# JSON output
python agent.py --ticker NVDA --json
```

---

## Configuration

| Env Var | Required | Default | Description |
|---------|----------|---------|-------------|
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
| `ticker` | | Stock ticker symbol (required, positional) |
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
# Research Apple
python agent.py AAPL

# Research Tesla with Anthropic
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 TSLA

# JSON output
python agent.py NVDA --json
```

---

## Sample Output

```
$ python agent.py AAPL

📈 Researching AAPL...

============================================================
📊 Apple Inc. (AAPL)
============================================================
**Price:** $175.43  |  **Market Cap:** $2.85T
**Sector:** Technology  |  **Industry:** Consumer Electronics
**P/E:** 28.5  |  **Forward P/E:** 26.2  |  **PEG:** 1.8
**52W Range:** $124.17 - $198.23
**Analyst:** BUY  |  **Target:** $200.00
**Dividend Yield:** 0.52%

🤖 AI Analysis:
----------------------------------------
## Investment Thesis
Apple maintains strong ecosystem lock-in with high-margin services revenue growing steadily. The iPhone replacement cycle and services expansion provide durable revenue streams.

## Key Strengths
- Unmatched ecosystem integration across hardware, software, and services
- Massive cash reserves ($160B+) enabling strategic investments and buybacks
- Growing services revenue (20%+ of total) with high margins

## Key Risks
- China revenue concentration (~20%) amid geopolitical tensions
- iPhone sales saturation in mature markets
- Regulatory pressure on App Store practices globally

## Valuation Assessment
Trading at ~28x P/E, premium to market but justified by quality earnings and services growth. PEG of 1.8 suggests fair valuation for growth rate.

## Verdict: HOLD
Strong fundamentals but limited upside at current levels. Consider on pullback below $165.
```

---

## Architecture

```
Ticker → [Yahoo Finance] → Stock Data → [LangChain Runnable] → LLM → Analysis + Formatted Output
```

### Components

| Component | Description |
|-----------|-------------|
| `get_stock_data()` | Fetches comprehensive data from Yahoo Finance via yfinance |
| `ANALYSIS_PROMPT` | System prompt for financial analyst persona |
| `format_number()` | Formats large numbers (B, M, T) for readability |

---

## Extending

### Add Technical Indicators

```python
def get_stock_data(self, ticker: str) -> dict:
    data = super().get_stock_data(ticker)
    # Add SMA, RSI, MACD, etc.
    hist = yf.Ticker(ticker).history(period="1y")
    data["sma_50"] = hist["Close"].rolling(50).mean().iloc[-1]
    data["rsi"] = calculate_rsi(hist["Close"])
    return data
```

### Custom Analysis Template

```python
CUSTOM_ANALYSIS_PROMPT = ANALYSIS_PROMPT + """
Also include:
- DCF valuation range
- Comparable company analysis
- ESG score assessment
"""
```

### Add Caching

```python
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_stock_data(ticker: str) -> dict:
    return get_stock_data(ticker)
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py AAPL --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Ticker length limited
- **Rate limiting**: yfinance respects Yahoo Finance rate limits
- **No financial advice**: Output is analysis, not investment advice
- **Data source**: Uses public Yahoo Finance data