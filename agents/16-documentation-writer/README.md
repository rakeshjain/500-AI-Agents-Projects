# Documentation Writer Agent

A LangChain agent that generates comprehensive documentation for Python modules including README, API reference, docstrings, and usage examples.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. Parses Python code structure (functions, classes, methods)
2. Generates professional README.md with:
   - Module title and description
   - Features list
   - Installation & Quick Start
   - API Reference with examples
   - Configuration & Error Handling
3. Adds Google-style docstrings to all functions/classes
4. Supports multiple output formats

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Generate documentation from file
python agent.py --file path/to/module.py

# Generate from inline code
python agent.py --code "def add(a, b): return a + b"

# Specific format
python agent.py --file module.py --format readme
python agent.py --file module.py --format docstrings
python agent.py --file module.py --format both

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file module.py

# JSON output
python agent.py --file module.py --json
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
| `--file` | `-f` | Python file to document |
| `--code` | `-c` | Inline code to document |
| `--format` | | Output format: `readme`, `docstrings`, `both` (default) |
| `--model` | `-m` | LLM model to use |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |
| `formats` | List supported output formats |

### Examples

```bash
# Generate docs from file
python agent.py --file path/to/module.py

# Generate from inline code
python agent.py --code "def add(a, b): return a + b"

# Only README
python agent.py --file module.py --format readme

# Only docstrings
python agent.py --file module.py --format docstrings

# Both (default)
python agent.py --file module.py --format both

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file module.py

# List formats
python agent.py formats
```

---

## Sample Output

### README Output
```markdown
# validators

A comprehensive validation library for user inputs including email, password, username, and date parsing.

## Features
- ✅ Email validation with RFC-compliant regex
- ✅ Secure password hashing with salt
- ✅ Flexible date parsing (multiple formats)
- ✅ Username validation (length, characters)
- ✅ Password strength enforcement
- ✅ Zero external dependencies (stdlib only)

## Installation
```bash
pip install validators
```

## Quick Start
```python
from validators import validate_email, hash_password, parse_date, UserValidator

# Validate email
is_valid = validate_email("user@example.com")  # True

# Hash password
hashed = hash_password("mySecurePass123", "random_salt")

# Parse date
date = parse_date("2024-01-15")  # datetime(2024, 1, 15)

# Validate user
validator = UserValidator()
ok, msg = validator.validate_username("john_doe")  # (True, "")
ok, msg = validator.validate_password("Secure123")  # (True, "")
```

## API Reference

### `validate_email(email: str) -> bool`
Validate email address format using RFC-compliant regex.

**Parameters:** `email` (str) - Email address to validate
**Returns:** `bool` - True if valid, False otherwise
**Example:** `validate_email("user@example.com")` → `True`

### `hash_password(password: str, salt: str = "") -> str`
Generate SHA-256 hash of password with optional salt.

**Parameters:** 
- `password` (str) - Password to hash
- `salt` (str, optional) - Salt for additional security
**Returns:** `str` - SHA-256 hex digest
**Example:** `hash_password("mypass", "salt")` → `"a1b2c3..."`

## Configuration
No environment variables required.

## Error Handling
- `ValueError`: Invalid date formats, empty inputs
- `TypeError`: Invalid argument types
- All functions include input validation
```

---

## Architecture

```
Input Code → [AST Parser] → Structure Extraction → [LangChain Runnable] → LLM → README + Docstrings
```

### Components

| Component | Description |
|-----------|-------------|
| `extract_structure()` | AST-based code structure extraction |
| `README_PROMPT` | System prompt for README generation |
| `DOCSTRING_PROMPT` | System prompt for Google-style docstrings |
| `RunnableLambda` | Wraps generation in LangChain Runnable |

---

## Extending

### Custom Docstring Style

```python
CUSTOM_DOCSTRING_PROMPT = DOCSTRING_PROMPT + """
Use NumPy style docstrings instead of Google style.
"""
```

### Add Type Hint Validation

```python
def validate_type_hints(code: str) -> list[str]:
    """Check for missing type hints."""
    tree = ast.parse(code)
    missing = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.returns is None:
                missing.append(f"{node.name} missing return type")
    return missing
```

### Custom Output Templates

```python
def generate_mkdocs(code: str, filename: str) -> str:
    """Generate MkDocs-compatible documentation."""
    # Custom template for MkDocs
    ...
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --code "def add(a, b): return a + b" --json
python agent.py formats
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Code length limited (default 100k chars)
- **File access**: Only reads specified file
- **No code execution**: Only generates docs, doesn't execute code
- **No external calls**: Only LLM API calls