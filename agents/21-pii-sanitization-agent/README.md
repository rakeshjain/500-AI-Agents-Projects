# PII Sanitization Agent

A client for the TrustBoost API that removes sensitive data (emails, phones, national IDs, bank accounts, API keys) from text before it reaches an LLM or external API. Built for autonomous agent pipelines where human review is not possible.

**Framework**: Custom (TrustBoost API client)  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama) for other agents  
**Difficulty**: ⭐ Beginner

---

## What it does

1. Takes input text that may contain PII (emails, phones, national IDs, bank accounts, API keys)
2. Sends text to TrustBoost API for sanitization
3. Returns sanitized text with PII redacted
3. Implements fail-closed behavior: never returns raw PII on error

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys (TRUSTBOOST_API_BASE, TRUSTBOOST_WALLET)

# Sanitize text
python agent.py --text "Call me at 555-123-4567, email a@b.com"

# Sanitize file
python agent.py --file input.txt

# Use different context
python agent.py --text "Patient John Doe, SSN 123-45-6789" --context medical

# Use paid tier
python agent.py --text "..." --tx-hash <solana-tx-hash>

# Use different LLM provider (for other agents)
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --text "..."

# JSON output
python agent.py --text "..." --json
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
| `TRUSTBOOST_API_BASE` | No | `https://api.trustboost.dev` | TrustBoost API endpoint |
| `TRUSTBOOST_WALLET` | No | `demo-agent` | Wallet address for TrustBoost |
| `AGENT_DEFAULT_MODEL` | No | `gpt-4o-mini` | Default model name |
| `AGENT_LOG_LEVEL` | No | `INFO` | Log level |

---

## CLI Reference

```bash
python agent.py --help
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--text` | | Text to sanitize |
| `--file` | | Path to a text file to sanitize |
| `--context` | | Context: `general`, `financial`, `legal`, `medical`, `code` (default: general) |
| `--tx-hash` | | `TRIAL` for free tier, or Solana tx hash (default: TRIAL) |
| `--model` | `-m` | LLM model to use (for other agents) |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |
| `contexts` | List supported contexts |

### Examples

```bash
# Basic sanitization
python agent.py --text "Call me at 555-123-4567, email a@b.com"

# From file
python agent.py --file input.txt

# Medical context
python agent.py --text "Patient John Doe, SSN 123-45-6789" --context medical

# Financial context
python agent.py --file transaction.txt --context financial

# Use paid tier
python agent.py --text "..." --tx-hash <solana-tx-hash>

# List contexts
python agent.py contexts
```

---

## Sample Output

```
INPUT : Hi, I'm Juan Pérez. My email is juan.perez@example.com and my phone is +1-555-123-4567. RFC: PEMJ880126MNEZSN01. Account 0123456789. API key sk-abc123fakekeynotreal0000000000.

RESULT :
  Status: success
  Risk: LOW
  Sanitized: Hi, I'm Juan Pérez. My email is [REDACTED] and my phone is [REDACTED]. RFC: [REDACTED]. Account [REDACTED]. API key [REDACTED].
```

JSON output:
```json
{
  "status": "success",
  "risk_category": "LOW",
  "sanitized_content": "Hi, I'm Juan Pérez. My email is [REDACTED] and my phone is [REDACTED]. RFC: [REDACTED]. Account [REDACTED]. API key [REDACTED].",
  "tx_hash": "TRIAL",
  "context": "general"
}
```

---

## Architecture

```
Input Text → [TrustBoost API] → Sanitized Output
                ↓
         Fail-closed on error
```

### Components

| Component | Description |
|-----------|-------------|
| `sanitize()` | Core function calling TrustBoost API |
| `parse_json_response()` | Robust JSON extraction |
| `PIISanitizationAgent` | LangChainAdapter wrapper |

---

## Supported Contexts

| Context | Description |
|---------|-------------|
| `general` | General purpose PII sanitization |
| `financial` | Financial documents, transactions |
| `legal` | Legal documents, contracts |
| `medical` | Medical records, HIPAA data |
| `code` | Source code, API keys, secrets |

---

## Extending

### Local Fallback

```python
def local_sanitize(text: str) -> str:
    """Fallback when TrustBoost unavailable."""
    import re
    patterns = [
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]'),
        (r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]'),
        (r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', '[CREDIT_CARD]'),
    ]
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)
    return text
```

### Batch Processing

```python
def batch_sanitize(texts: list[str], context: str = "general") -> list[dict]:
    """Sanitize multiple texts."""
    return [sanitize(t, context) for t in texts]
```

### Audit Logging

```python
def sanitize_with_audit(text: str, context: str, user_id: str) -> dict:
    result = sanitize(text, context)
    log_audit(user_id, context, result.get("risk_category"))
    return result
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --text "test" --json
python agent.py contexts
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output, never raw PII
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Text length limited (default 100k chars)
- **Context validation**: Only supported contexts accepted
- **No PII storage**: Text processed but not persisted
- **External API**: Calls TrustBoost API over HTTPS
- **Free tier**: 50 sanitizations with TRIAL tx_hash