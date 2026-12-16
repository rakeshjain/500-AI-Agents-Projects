# SQL Query Agent

A LangChain agent that connects to a SQLite database and answers natural language questions by generating and executing SQL queries.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. Connects to a SQLite database (read-only by default for safety)
2. Translates natural language questions into SQL queries
3. Executes queries and returns formatted answers
4. Includes demo e-commerce database for testing

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Use demo database with a question
python agent.py --question "How many customers are from USA?"

# Use your own database
python agent.py --db path/to/your.db --question "Total sales by category"

# Interactive mode
python agent.py --db your.db

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --db data.sqlite --question "Top 5 customers"

# JSON output
python agent.py --db data.sqlite --question "test" --json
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
| `--db` | | SQLite database path (default: demo.sqlite) |
| `--question` | `-q` | Natural language question (omit for interactive) |
| `--allow-write` | | Open database read-write (default: read-only) |
| `--model` | `-m` | LLM model to use |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |
| `tables` | List database tables |

### Examples

```bash
# Demo database question
python agent.py --question "How many customers from USA?"

# Custom database
python agent.py --db sales.db --question "Total revenue by product category"

# Interactive mode
python agent.py --db sales.db

# Read-write mode (for INSERT/UPDATE)
python agent.py --db data.db --allow-write --question "Insert new customer..."

# Show tables
python agent.py tables --db sales.db
```

---

## Sample Output

```
$ python agent.py --question "How many customers from USA?"

[bold green]Answer:[/bold green] There are 2 customers from USA: Alice Johnson and Diana Prince.
```

Interactive mode:
```
$ python agent.py --db sales.db

[bold cyan]SQL Agent ready.[/bold cyan] Ask questions in natural language. Type 'quit' to exit.

[dim]Connected to: sales.db (read-only)[/dim]
[dim]Tables: customers, products, orders[/dim]

[bold]You:[/bold] Show me all electronics products
[bold green]Agent:[/bold green] The electronics products are: Laptop Pro ($1299.99, 45 in stock), Wireless Mouse ($29.99, 200 in stock).

[bold]You:[/bold] What's the total revenue?
[bold green]Agent:[/bold green] Total revenue from all orders is $3399.91.
```

---

## Demo Database Schema

The agent includes a demo e-commerce database with three tables:

```sql
customers (id, name, email, country, created_at)
products (id, name, category, price, stock)
orders (id, customer_id, product_id, quantity, total, order_date)
```

Sample data: 4 customers, 4 products, 6 orders.

---

## Architecture

```
Natural Language → [LangChain SQL Agent] → [SQLDatabaseToolkit] → SQLite → Results → Answer
```

### Components

| Component | Description |
|-----------|-------------|
| `SQLDatabase` | LangChain wrapper for SQLite |
| `SQLDatabaseToolkit` | Provides SQL tools (query, schema, etc.) |
| `create_sql_agent` | Creates ReAct agent for SQL generation |
| `AgentExecutor` | Executes agent with error handling |

---

## Safety Features

- **Read-only by default**: Uses SQLite URI with `mode=ro` to prevent accidental writes
- **Explicit opt-in**: `--allow-write` flag required for write operations
- **Input validation**: Question length limited
- **Fail-closed**: Errors return redacted output
- **Secret redaction**: API keys hidden from logs

---

## Extending

### Custom Database

```python
agent = SQLQueryAgent(
    config=config,
    db_path="production.db",
    read_only=True  # Keep read-only for safety
)
```

### Add Custom Tables

Override `build_runnable` to include additional context:

```python
def build_runnable(self) -> AgentExecutor:
    executor = super().build_runnable()
    # Add custom instructions to agent prompt
    return executor
```

### Post-Process Results

Override `map_result_to_output`:

```python
def map_result_to_output(self, result: Any) -> AgentOutput:
    output = super().map_result_to_output(result)
    # Add query explanation, execution time, etc.
    return output
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --question "test" --json
python agent.py tables --db demo.sqlite
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Query length limited (default 100k chars)
- **Read-only default**: Prevents accidental data modification
- **SQL injection protection**: Uses parameterized queries via LangChain toolkit
- **No arbitrary code execution**: Only SQL via approved toolkit