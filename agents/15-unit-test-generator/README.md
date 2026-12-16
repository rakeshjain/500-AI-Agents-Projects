# Unit Test Generator Agent

A LangChain agent that analyzes Python code and generates comprehensive pytest test suites covering happy paths, edge cases, and error conditions.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. Accepts Python code (from file or inline)
2. Generates comprehensive pytest test suite with:
   - Happy path tests (normal expected inputs)
   - Edge case tests (boundary values, empty inputs)
   - Error condition tests (invalid inputs, exceptions)
   - Pytest fixtures where appropriate
   - Parametrized tests for repetitive patterns
   - Mocked external dependencies
   - Descriptive test names and docstrings

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Generate tests from file
python agent.py --file path/to/module.py

# Generate tests from inline code
python agent.py --code "def add(a, b): return a + b"

# Custom output file
python agent.py --file module.py --output test_module.py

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
| `--file` | `-f` | Python file to generate tests for |
| `--code` | `-c` | Inline code to generate tests for |
| `--output` | `-o` | Output file path (default: test_<name>.py) |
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
# Generate tests from file
python agent.py --file path/to/module.py

# Generate tests from inline code
python agent.py --code "def add(a, b): return a + b"

# Custom output file
python agent.py --file module.py --output test_module.py

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file module.py
```

---

## Sample Output

```
$ python agent.py --file shopping_cart.py

🧪 Generating tests for: shopping_cart

✅ Tests generated!
Saved to: test_shopping_cart.py
Run with: pytest test_shopping_cart.py -v

============================================================
import pytest
from unittest.mock import MagicMock, patch
from shopping_cart import calculate_discount, find_longest_word, ShoppingCart


class TestCalculateDiscount:
    """Tests for calculate_discount function."""

    @pytest.mark.parametrize("price,discount,expected", [
        (100.0, 20.0, 80.0),
        (50.0, 0.0, 50.0),
        (200.0, 100.0, 0.0),
        (99.99, 50.0, 49.995),
    ])
    def test_happy_path(self, price, discount, expected):
        """Test normal discount calculations."""
        result = calculate_discount(price, discount)
        assert result == pytest.approx(expected)

    def test_zero_price(self):
        """Test zero price edge case."""
        assert calculate_discount(0.0, 50.0) == 0.0

    def test_negative_price_raises_error(self):
        """Test negative price raises ValueError."""
        with pytest.raises(ValueError, match="Price cannot be negative"):
            calculate_discount(-10.0, 10.0)

    def test_invalid_discount_low_raises_error(self):
        """Test discount below 0 raises ValueError."""
        with pytest.raises(ValueError, match="Discount must be between 0 and 100"):
            calculate_discount(100.0, -5.0)

    def test_invalid_discount_high_raises_error(self):
        """Test discount above 100 raises ValueError."""
        with pytest.raises(ValueError, match="Discount must be between 0 and 100"):
            calculate_discount(100.0, 150.0)


class TestFindLongestWord:
    """Tests for find_longest_word function."""

    def test_happy_path(self):
        """Test normal text input."""
        assert find_longest_word("hello world") == "hello"
        assert find_longest_word("the quick brown fox") == "quick"

    def test_empty_string(self):
        """Test empty string edge case."""
        assert find_longest_word("") == ""

    def test_whitespace_only(self):
        """Test whitespace only edge case."""
        assert find_longest_word("   ") == ""

    def test_single_word(self):
        """Test single word input."""
        assert find_longest_word("hello") == "hello"

    def test_tie_returns_first(self):
        """Test tie returns first occurrence."""
        assert find_longest_word("cat dog") == "cat"


class TestShoppingCart:
    """Tests for ShoppingCart class."""

    @pytest.fixture
    def cart(self):
        """Create a fresh cart for each test."""
        return ShoppingCart()

    def test_add_item(self, cart):
        """Test adding item to cart."""
        cart.add_item("apple", 1.00, 3)
        assert cart.items["apple"] == {"price": 1.00, "quantity": 3}

    def test_add_duplicate_item_increments_quantity(self, cart):
        """Test adding same item increments quantity."""
        cart.add_item("apple", 1.00, 2)
        cart.add_item("apple", 1.00, 3)
        assert cart.items["apple"]["quantity"] == 5

    def test_add_item_negative_price_raises_error(self, cart):
        """Test negative price raises ValueError."""
        with pytest.raises(ValueError, match="Price cannot be negative"):
            cart.add_item("apple", -1.00)

    def test_add_item_zero_quantity_raises_error(self, cart):
        """Test zero quantity raises ValueError."""
        with pytest.raises(ValueError, match="Quantity must be at least 1"):
            cart.add_item("apple", 1.00, 0)

    def test_remove_item(self, cart):
        """Test removing item from cart."""
        cart.add_item("apple", 1.00, 2)
        cart.remove_item("apple")
        assert "apple" not in cart.items

    def test_remove_nonexistent_item_raises_error(self, cart):
        """Test removing nonexistent item raises KeyError."""
        with pytest.raises(KeyError, match="Item 'apple' not in cart"):
            cart.remove_item("apple")

    def test_total_empty_cart(self, cart):
        """Test total of empty cart."""
        assert cart.total() == 0.0

    def test_total_with_items(self, cart):
        """Test total calculation with multiple items."""
        cart.add_item("apple", 1.00, 2)
        cart.add_item("banana", 0.50, 4)
        assert cart.total() == 4.00  # 2*1.00 + 4*0.50
```

---

## Architecture

```
Input Code → [LangChain Runnable] → LLM → Test File Content
```

### Components

| Component | Description |
|-----------|-------------|
| `TEST_PROMPT` | System prompt for test engineer persona with 9 requirements |
| `generate_tests()` | Core generation function using LLM |
| `RunnableLambda` | Wraps generation in LangChain Runnable |

---

## Extending

### Custom Test Requirements

```python
CUSTOM_TEST_PROMPT = TEST_PROMPT + """
10. Include property-based tests with hypothesis
11. Add performance benchmarks for critical functions
12. Test async functions with pytest-asyncio
"""
```

### Custom Output Format

```python
def map_result_to_output(self, result: Any) -> AgentOutput:
    tests = result.get("tests", "")
    # Add custom header
    tests = "# Auto-generated tests\n# Generated at: " + datetime.now().isoformat() + "\n\n" + tests
    return super().map_result_to_output({"tests": tests})
```

### Add Coverage Validation

```python
def validate_generated_tests(tests: str) -> bool:
    """Validate generated tests have required structure."""
    required = ["def test_", "import pytest", "def test_"]
    return all(req in tests for req in required)
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --code "def add(a, b): return a + b" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Code length limited (default 100k chars)
- **File access**: Only reads specified file
- **No code execution**: Only generates tests, doesn't run them
- **No external calls**: Only LLM API calls