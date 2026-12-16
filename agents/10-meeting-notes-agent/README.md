# Meeting Notes Agent

A LangChain agent that converts meeting transcript text into structured meeting notes with summary, action items, decisions, and follow-ups.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐ Beginner

---

## What it does

1. Accepts meeting transcript (from file or direct text input)
2. Uses LLM to extract structured meeting notes:
   - Meeting title, date, participants, duration estimate
   - Executive summary
   - Key decisions made
   - Action items with owners and due dates
   - Discussion topics
   - Blockers
   - Next meeting schedule
   - Follow-up questions
3. Outputs formatted Markdown notes

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# From transcript file
python agent.py --transcript meeting.txt

# From direct text
python agent.py --text "Sarah: Let's start... John: We need to decide..."

# Custom output file
python agent.py --transcript meeting.txt --output notes.md

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --transcript meeting.txt

# JSON output
python agent.py --transcript meeting.txt --json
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
| `--transcript` | | Path to transcript text file |
| `--text` | | Transcript text directly |
| `--output` | `-o` | Markdown output path (default: meeting_notes.md) |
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
# From transcript file
python agent.py --transcript meeting.txt

# From direct text
python agent.py --text "Sarah: Let's start... John: We need to decide..."

# Custom output file
python agent.py --transcript meeting.txt --output my_notes.md

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --transcript meeting.txt
```

---

## Sample Output

```
# Q4 Product Roadmap Meeting
**Date:** 2024-11-03  |  **Duration:** 45 minutes
**Participants:** Sarah, John, Mike, Lisa

## Summary
The team discussed the Q4 product roadmap, deciding on a November 15th feature freeze date. Payment integration is the main blocker, with John escalating to PaymentCo.

## Key Decisions
- Feature freeze set for November 15th
- Social login feature cut from Q4 release, moved to Q1 backlog

## Action Items
- [ ] **Escalate PaymentCo API docs** — Owner: John | Due: End of today
- [ ] **Complete payment integration** — Owner: Lisa | Due: November 10th
- [ ] **Start testing payment integration** — Owner: Mike | Due: November 11th

## Blockers
- PaymentCo API documentation not received (emailed twice, no response)

## Next Meeting
November 10th
```

---

## Architecture

```
Transcript Text → [LangChain Runnable] → LLM → Structured JSON → Markdown Format
```

### Components

| Component | Description |
|-----------|-------------|
| `NOTES_PROMPT` | System prompt for meeting notes extraction |
| `parse_json_response()` | Robust JSON extraction from LLM response |
| `format_notes()` | Converts structured JSON to formatted Markdown |

---

## Extending

### Custom Meeting Template

```python
CUSTOM_NOTES_PROMPT = NOTES_PROMPT + """
Also include:
- "risks": ["risk 1", "risk 2"]
- "budget_impact": "description"
- "stakeholder_approvals": ["name1", "name2"]
"""
```

### Add Speaker Diarization Integration

```python
def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
    transcript = input.query
    # Pre-process with speaker diarization if needed
    if input.context.get("diarize"):
        transcript = diarize_transcript(transcript)
    return {"transcript": transcript}
```

### Export Formats

Add PDF, DOCX, or Confluence export options.

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --text "test meeting" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Transcript length limited (default 100k chars)
- **No PII storage**: Meeting content processed but not persisted
- **No external calls**: Only LLM API calls