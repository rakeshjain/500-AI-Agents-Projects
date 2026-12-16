# Data Analysis Agent

A LangChain agent that loads CSV/Excel files and answers analytical questions using pandas code generation.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. Loads a CSV or Excel file into a pandas DataFrame
2. Uses LangChain's pandas dataframe agent to generate and execute Python code
3. Answers natural language questions about the data
4. Includes sample sales dataset for demo

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Analyze sample data
python agent.py --question "What is the total revenue by product?"

# Analyze your own file
python agent.py --file sales.csv --question "Monthly revenue trend?"

# Interactive mode
python agent.py --file data.xlsx

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file data.csv --question "Top 5 products"

# JSON output
python agent.py --file data.csv --question "Total revenue" --json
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
| `--file` | | CSV or Excel file to analyze (default: sample_data.csv) |
| `--question` | `-q` | Single question (omit for interactive mode) |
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
# Sample data question
python agent.py --question "What is the total revenue by product?"

# Custom file
python agent.py --file sales.csv --question "Monthly revenue trend?"

# Interactive mode
python agent.py --file data.xlsx

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --file data.csv --question "Top products"
```

---

## Sample Output

```
$ python agent.py --question "What is the total revenue by product?"

Answer: Based on the data, total revenue by product:
- Laptop: $1,245,678.90
- Phone: $987,654.32
- Tablet: $543,210.98
- Monitor: $321,098.76
- Keyboard: $123,456.78
```

Interactive mode:
```
$ python agent.py --file sales.csv

Data Analysis Agent ready. Ask questions about your data. Type 'quit' to exit.

Loaded: sales.csv (1000 rows × 6 columns)

Example questions:
  - What is the total revenue by product?
  - Which region has the highest average order value?
  - Show me the top 5 sales days

You: What is the average order value by region?
Agent: The average order value by region:
- North: $1,234.56
- South: $1,123.45
- East: $1,345.67
- West: $1,456.78
```

---

## Architecture

```
CSV/Excel File → [pandas DataFrame] → [LangChain Pandas Agent] → LLM → Python Code → Results → Answer
```

### Components

| Component | Description |
|-----------|-------------|
| `create_sample_data()` | Generates demo sales dataset |
| `create_pandas_dataframe_agent()` | LangChain agent for pandas operations |
| `AgentExecutor` | Executes generated Python code safely |

---

## Safety Warning

⚠️ **This agent executes model-generated Python code.** Only use with trusted prompts and non-sensitive data. The `--allow-dangerous-code` flag is required (enabled by default in this refactored version for simplicity).

For production use, consider:
- Sandboxed execution environment
- Query allowlisting
- Data anonymization

---

## Extending

### Custom Data Loading

```python
class CustomDataAgent(DataAnalysisAgent):
    def _load_data(self):
        # Add support for Parquet, JSON, databases, etc.
        ...
```

### Add Query Validation

```python
def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
    # Sanitize/validate question before execution
    if "drop" in input.query.lower() or "delete" in input.query.lower():
        raise ValueError("Destructive operations not allowed")
    return super().map_input_to_runnable(input)
```

### Custom Output Formatting

Override `map_result_to_output` to add charts, tables, etc.

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --question "test" --json
```

---

## Security Notes

- **Code execution**: Executes model-generated Python (sandboxed by pandas agent)
- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Question length limited (default 100k chars)
- **No arbitrary code**: Only pandas operations via approved agent
- **Data privacy**: Consider data sensitivity before uploading