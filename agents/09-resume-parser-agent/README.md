# Resume Parser Agent

A LangChain agent that extracts structured information from resume text or PDF and provides job fit analysis against a job description.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐ Beginner

---

## What it does

1. Parses resume text or PDF to extract structured information:
   - Contact info (name, email, phone, location, LinkedIn, GitHub)
   - Professional summary
   - Years of experience
   - Current title
   - Skills (languages, frameworks, tools, soft skills)
   - Work experience with highlights
   - Education
   - Certifications
   - Languages spoken

2. Optional: Scores candidate fit against a job description:
   - Fit score (0-100)
   - Fit label (Excellent/Good/Fair/Poor)
   - Strengths and gaps
   - Hiring recommendation

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Parse resume from file
python agent.py --resume resume.txt

# Parse PDF resume
python agent.py --resume resume.pdf

# Parse with job fit analysis
python agent.py --resume resume.txt --job-desc "Senior Python Developer with 5+ years experience in FastAPI, Kubernetes, and AWS"

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --resume resume.txt

# Use sample resume
python agent.py

# JSON output
python agent.py --resume resume.txt --json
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
| `--resume` | | Path to resume file (.txt or .pdf) |
| `--job-desc` | | Job description to match against |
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
# Parse resume file
python agent.py --resume resume.txt

# Parse PDF
python agent.py --resume resume.pdf

# With job fit analysis
python agent.py --resume resume.txt --job-desc "Senior Python Developer with 5+ years experience in FastAPI, Kubernetes, and AWS"

# Use sample resume
python agent.py

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --resume resume.txt
```

---

## Sample Output

```
$ python agent.py --resume resume.txt --job-desc "Senior Python Developer"

============================================================
PARSED RESUME
============================================================
Name: Jane Doe
Title: Senior Software Engineer
Experience: 7 years
Skills: Python, JavaScript, SQL, Bash

Summary: Senior Python developer with 7 years of experience building scalable web applications and data pipelines. Led teams of 5-8 engineers at Series B startups.

============================================================
JOB FIT ANALYSIS
============================================================
🟢 Fit Score: 85/100 (Good)
✅ Strengths: Python expertise, FastAPI experience, Kubernetes, AWS
⚠️  Gaps: No explicit mention of CI/CD pipelines
🎯 Recommendation: Hire
💭 Strong technical match with required Python, FastAPI, and Kubernetes skills. Leadership experience aligns with senior role expectations.
```

---

## Architecture

```
Resume File/Text → [Text Extraction] → [LangChain Runnable] → LLM → Structured JSON (Profile + Fit)
```

### Components

| Component | Description |
|-----------|-------------|
| `read_resume_text()` | Extracts text from .txt or .pdf files |
| `PARSE_PROMPT` | System prompt for resume parsing to JSON |
| `FIT_PROMPT` | System prompt for job fit scoring |
| `parse_json_response()` | Robust JSON extraction from LLM response |

---

## Extending

### Custom Resume Fields

```python
CUSTOM_PARSE_PROMPT = PARSE_PROMPT + """
Also include:
- "projects": [{"name": "...", "description": "...", "tech_stack": [...]}]
- "publications": ["..."]
- "awards": ["..."]
"""
```

### Add PII Redaction

```python
def map_result_to_output(self, result: Any) -> AgentOutput:
    profile = result.get("profile", {})
    # Redact PII before output
    profile = redact_pii(profile)
    return super().map_result_to_output(result)
```

### Custom Fit Criteria

Modify `FIT_PROMPT` to add company-specific evaluation criteria.

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --json
python agent.py --resume sample.txt --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Resume content length limited (default 100k chars)
- **PII handling**: Resume data processed but not stored
- **No external calls**: Only LLM API calls (no third-party resume services)
- **PDF processing**: Uses pypdf for local text extraction