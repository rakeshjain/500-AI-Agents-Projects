# PDF Q&A Agent

A LlamaIndex agent that loads a PDF, indexes it, and answers questions about its content with source citations.

**Framework**: LlamaIndex  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐ Beginner

---

## What it does

1. Loads a PDF document and creates a vector index
2. Answers questions using semantic search + LLM synthesis
3. Maintains conversation history for follow-up questions
4. Provides source citations for each answer

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Single question mode
python agent.py --pdf document.pdf --question "What is the main finding?"

# Interactive mode (chat)
python agent.py --pdf document.pdf

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --pdf doc.pdf --question "Summarize"

# JSON output
python agent.py --pdf doc.pdf --question "test" --json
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
| `AGENT_LLAMAINDEX_CHUNK_SIZE` | No | `512` | Chunk size for indexing |
| `AGENT_LLAMAINDEX_CHUNK_OVERLAP` | No | `50` | Chunk overlap for indexing |

---

## CLI Reference

```bash
python agent.py --help
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--pdf` | | Path to PDF file (required) |
| `--question` | `-q` | Single question (omit for interactive mode) |
| `--model` | `-m` | LLM model to use |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Examples

```bash
# Single question
python agent.py --pdf report.pdf --question "What are the key findings?"

# Interactive chat
python agent.py --pdf report.pdf

# With specific model
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --pdf doc.pdf --question "Summarize"
```

---

## Sample Output

```
$ python agent.py --pdf report.pdf --question "What is the main conclusion?"

[bold green]Answer:[/bold green] The document concludes that AI agents will transform knowledge work by 2025, with multi-agent systems becoming the dominant paradigm for complex tasks.

[dim]Sources: report.pdf[/dim]
```

Interactive mode:
```
$ python agent.py --pdf report.pdf

[bold cyan]PDF Q&A Agent ready.[/bold cyan] Type 'quit' to exit.

[dim]Indexed: report.pdf[/dim]

[bold]You:[/bold] What is the main finding?
[bold green]Agent:[/bold green] The main finding is that AI agents show 40% productivity gains...

[bold]You:[/bold] Can you elaborate on the methodology?
[bold green]Agent:[/bold green] The study used a controlled experiment with 500 participants...
```

---

## Architecture

```
PDF File → [SimpleDirectoryReader] → [VectorStoreIndex] → [Query/Chat Engine] → LLM → Answer + Sources
```

### Components

| Component | Description |
|-----------|-------------|
| `SimpleDirectoryReader` | Loads PDF and extracts text |
| `VectorStoreIndex` | Creates embeddings for semantic search |
| `QueryEngine` | Single-question retrieval + synthesis |
| `ChatEngine` | Conversational mode with memory |
| `ChatMemoryBuffer` | Manages conversation history (4096 tokens) |

---

## Extending

### Custom Chunking

```python
class CustomPDFQAAgent(PDFQAAgent):
    def build_index(self) -> VectorStoreIndex:
        Settings.chunk_size = 1024  # Larger chunks
        Settings.chunk_overlap = 100
        return super().build_index()
```

### Add Metadata Filtering

```python
def build_query_engine(self, index: VectorStoreIndex) -> BaseQueryEngine:
    return index.as_query_engine(
        similarity_top_k=10,
        filters=MetadataFilters(filters=[...])
    )
```

### Custom Response Format

Override `map_response_to_output`:

```python
def map_response_to_output(self, response: Any, input: AgentInput) -> AgentOutput:
    result = response.response
    # Add confidence scores, page numbers, etc.
    return AgentOutput(result=result, metadata={...})
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --pdf sample.pdf --question "test" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Query length limited (default 100k chars)
- **File access**: Only reads specified PDF file
- **No code execution**: Only semantic search + LLM synthesis