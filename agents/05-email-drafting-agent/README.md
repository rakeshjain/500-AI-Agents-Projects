# Email Drafting Agent

A CrewAI two-agent crew that drafts professional emails with context analysis and tone control.

**Framework**: CrewAI  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐ Beginner

---

## What it does

1. **Analyst agent** analyzes the email context, extracts key points, and defines structure
2. **Writer agent** drafts the complete professional email based on the analysis
3. Supports tone presets for different communication styles

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Draft email with defaults
python agent.py

# Custom context, tone, and recipient
python agent.py --context "Follow up on Q3 proposal sent last week" --tone professional --recipient "client"

# Use tone preset
python agent.py --tone persuasive --context "Propose new partnership" --recipient "CEO"

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --context "Meeting follow up"

# JSON output
python agent.py --context "test" --json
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
| `AGENT_TEMPERATURE` | No | `0.3` | Sampling temperature |
| `AGENT_LOG_LEVEL` | No | `INFO` | Log level |

---

## CLI Reference

```bash
python agent.py --help
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--context` | `-c` | Email context/purpose |
| `--tone` | `-t` | Email tone or preset |
| `--recipient` | `-r` | Who the email is for |
| `--model` | `-m` | LLM model to use |
| `--temperature` | | Sampling temperature |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |
| `tones` | List available tone presets |

### Tone Presets

| Preset | Description |
|--------|-------------|
| `professional` | Formal, courteous, business-appropriate |
| `friendly` | Warm, approachable, conversational |
| `concise` | Brief, direct, to-the-point |
| `persuasive` | Compelling, action-oriented, convincing |
| `apologetic` | Sincere, empathetic, solution-focused |
| `follow-up` | Polite, persistent, value-adding |

### Examples

```bash
# Default email
python agent.py

# Custom email
python agent.py --context "Follow up on Q3 proposal" --tone professional --recipient "client"

# Use preset
python agent.py --tone persuasive --context "Propose partnership" --recipient "CEO"

# List all presets
python agent.py tones
```

---

## Sample Output

```
$ python agent.py --context "Follow up on product demo" --tone professional --recipient "client"

============================================================
DRAFTED EMAIL
============================================================
Subject: Following up on our product demo

Hi [Client Name],

I hope this email finds you well. I wanted to follow up on the product demo we conducted last Tuesday. It was great to walk you through the key features and discuss how our solution can address your team's challenges.

Based on our conversation, I understand that [key pain point] is a top priority for your team. Our platform directly addresses this by [specific value proposition].

Next steps:
- I've attached a detailed proposal with pricing options
- Happy to schedule a technical deep-dive with your engineering team
- Available for a quick call this week to answer any questions

Looking forward to your thoughts.

Best regards,
[Your Name]
[Your Title]
[Company Name]
```

---

## Architecture

```
Input (context, tone, recipient) 
    → [Analyst Agent] → Email Brief
    → [Writer Agent] → Formatted Email
```

### Crew Structure

| Agent | Role | Goal |
|-------|------|------|
| Analyst | Email Context Analyst | Extract purpose, key points, CTA, subject line |
| Writer | Professional Email Writer | Draft complete email with all components |

### Process

Sequential: Analyst → Writer (context passed via CrewAI task context)

---

## Extending

### Add Custom Tone

```python
class CustomEmailAgent(EmailDraftingAgent):
    TONE_PRESETS = {
        **EmailDraftingAgent.TONE_PRESETS,
        "technical": "precise, detailed, implementation-focused",
    }
```

### Add Template Support

```python
def build_crew(self) -> Crew:
    # Add template variable interpolation
    analyze_task = create_task(
        description="""Analyze email requirement:
Context: {context}
Recipient: {recipient}
Tone: {tone}
Template: {template}  # New variable
...
```

### Multi-Language Support

Add language parameter and update agent backstories accordingly.

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --context "test" --json
python agent.py tones
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Context length limited (default 100k chars)
- **No PII storage**: Email content not persisted
- **Tone presets**: Prevent injection via predefined options