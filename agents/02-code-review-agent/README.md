# Code Review Agent

An AI agent that reviews code for bugs, security issues, performance problems, and style violations.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐ Beginner

---

## What it does

Reviews code and provides structured feedback covering:
1. **Bugs & Correctness** — logic errors, edge cases, exception handling
2. **Security Issues** — injection risks, secrets exposure, unsafe operations
4. **Performance** — inefficiencies, unnecessary computation, memory issues
5. **Code Style** — PEP 8 violations, naming conventions, readability
6. **Improvements** — refactoring suggestions, better patterns

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Review a file
python agent.py --file path/to/your/code.py

# Review inline code
python agent.py --code "def divide(a, b): return a / b"

# Review non-Python code
python agent.py --file app.js --language javascript

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file main.py

# JSON output
python agent.py --file main.py --json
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
| `--file` | `-f` | Path to file to review |
| `--code` | `-c` | Inline code snippet to review |
| `--language` | `-l` | Programming language (default: python) |
| `--model` | `-m` | LLM model to use |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Examples

```bash
# Review a Python file
python agent.py --file src/main.py

# Review inline code
python agent.py --code "def foo(): return bar()"

# Review JavaScript with specific model
python agent.py --file app.js --language javascript --model gpt-4o

# Anthropic provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file main.py
```

---

## Sample Output

```
🔍 Reviewing: example.py

============================================================
📋 CODE REVIEW
============================================================
## Overall: 🟡 Needs Work

### 1. Bugs & Correctness
- `divide(a, b)` has no zero-division check → `ZeroDivisionError` on `b=0`

### 2. Security Issues
- No input validation on external parameters

### 3. Performance
- No caching for repeated calls

### 4. Code Style
- Missing type hints
- Function name could be more descriptive

### 5. Improvements
- Add type hints: `def divide(a: float, b: float) -> float`
- Raise `ValueError` for `b == 0` with descriptive message
```

---

## Supported Languages

The agent auto-detects language from file extension, or use `--language`:
- Python (`.py`)
- JavaScript (`.js`)
- TypeScript (`.ts`)
- Java (`.java`)
- Go (`.go`)
- Rust (`.rs`)
- C/C++ (`.cpp`, `.c`)
- C# (`.cs`)
- Ruby (`.rb`)
- PHP (`.php`)

---

## Architecture

```
Input (file/code) → [LangChain Runnable] → LLM → Structured Review
```

### Components

| Component | Description |
|-----------|-------------|
| `SYSTEM_PROMPT` | Expert code reviewer persona with 5 review categories |
| `review_code()` | Core review function using LLM |
| `LangChainAdapter` | Base class integrating with shared core |

---

## Extending

### Custom Review Categories

```python
CUSTOM_SYSTEM_PROMPT = SYSTEM_PROMPT + """

6. **Documentation** — missing docstrings, unclear comments
7. **Testing** — missing tests, testability concerns
"""
```

### Add Language-Specific Rules

```python
def review_code(code: str, language: str) -> str:
    lang_prompts = {
        "python": "Check for PEP 8, type hints, async patterns",
        "javascript": "Check for ESLint rules, async/await, strict mode",
        # ...
    }
    prompt = SYSTEM_PROMPT + f"\nLanguage-specific: {lang_prompts.get(language, '')}"
    # ...
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --code "def test(): pass" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Code length limited (default 100k chars)
- **No code execution**: Only static analysis via LLM