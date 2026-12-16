# Customer Support Agent

A LangGraph agent with RAG that handles customer queries using a knowledge base and routes complex issues to human escalation.

**Framework**: LangGraph  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐⭐ Advanced

---

## What it does

1. Loads knowledge base from text/markdown files (or uses built-in sample)
2. Uses RAG (FAISS vectorstore) to retrieve relevant context for queries
3. Detects escalation keywords and routes complex issues to human support
4. Maintains conversation history for multi-turn interactions
5. Provides case ID for escalated issues

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Run with sample knowledge base
python agent.py

# Run with custom knowledge base directory
python agent.py --kb-dir ./docs/

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022

# JSON output
python agent.py --json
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
| `AGENT_TEMPERATURE` | No | `0.2` | Sampling temperature |
| `AGENT_LOG_LEVEL` | No | `INFO` | Log level |

---

## CLI Reference

```bash
python agent.py --help
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--kb-dir` | | Directory containing .txt or .md support knowledge base files |
| `--model` | `-m` | LLM model to use |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |
| `escalation-keywords` | List escalation trigger keywords |

### Examples

```bash
# Run with sample KB
python agent.py

# Custom knowledge base
python agent.py --kb-dir ./docs/

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022

# List escalation keywords
python agent.py escalation-keywords
```

---

## Sample Interaction

```
Customer Support Agent (CloudSync Pro)
Type 'quit' to exit

Customer: How do I reset my password?
Agent: Go to the login page, click 'Forgot Password', enter your email. The reset link expires in 1 hour.

Customer: I want a refund, this is fraud!
Agent [ESCALATED]: I understand your concern and I want to make sure this gets the attention it deserves. I'm connecting you with a senior support specialist who can resolve this directly. You'll hear back within 2 hours. Your case ID is #12345.
```

---

## Architecture

```
User Query → [Retrieve Node] → FAISS Vectorstore
    → [Check Escalation] → Keyword Match
    → [Generate Node] → LLM (with context or escalation message)
```

### Graph Nodes

| Node | Description |
|------|-------------|
| `retrieve` | FAISS similarity search on knowledge base |
| `check_escalation` | Checks for escalation keywords |
| `generate` | LLM response (with KB context or escalation) |

### State Schema

```python
class SupportState(TypedDict):
    messages: Annotated[list, add_messages]
    user_input: str
    retrieved_context: str
    response: str
    escalate: bool
```

---

## Knowledge Base

The agent loads documents from:
- **Sample KB** (built-in): 8 documents about CloudSync Pro
- **Custom KB** (via `--kb-dir`): All `.txt` and `.md` files in directory

Documents are split into chunks (200 chars, 20 overlap) and embedded with OpenAIEmbeddings.

---

## Extending

### Custom Escalation Logic

```python
CUSTOM_ESCALATION_KEYWORDS = ESCALATION_KEYWORDS + [
    "complaint", "angry", "unacceptable", "terrible"
]

def check_escalation(state: SupportState) -> SupportState:
    text = state["user_input"].lower()
    needs_escalation = any(kw in text for kw in CUSTOM_ESCALATION_KEYWORDS)
    return {"escalate": needs_escalation}
```

### Custom Knowledge Base

```bash
# Create docs/ directory with .txt or .md files
mkdir docs
echo "Product: MyApp. Features: feature1, feature2." > docs/product.txt
echo "FAQ: How to login? Go to /login." > docs/faq.md

# Run with custom KB
python agent.py --kb-dir ./docs/
```

### Add Conversation Persistence

```python
def map_state_to_output(self, state: dict) -> AgentOutput:
    # Save to database
    save_conversation(state["messages"])
    return super().map_state_to_output(state)
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py escalation-keywords
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Query length limited (default 100k chars)
- **Escalation detection**: Keyword-based, not ML (transparent, auditable)
- **Conversation memory**: In-memory only, not persisted by default
- **No PII logging**: Customer queries not logged in detail