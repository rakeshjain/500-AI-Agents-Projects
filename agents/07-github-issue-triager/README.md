# GitHub Issue Triager

A LangGraph agent that analyzes GitHub issues and produces structured triage reports with severity, category, labels, and assignee recommendations.

**Framework**: LangGraph  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. Accepts GitHub issue URL or direct title/body input
2. Fetches issue details from GitHub API (if URL provided)
3. Analyzes issue using LLM and produces JSON triage result:
   - Severity: critical/high/medium/low
   - Category: bug/feature/documentation/question/performance/security
   - Priority score: 1-10
   - Suggested labels
   - Assignee type recommendation
   - Reproduction clarity assessment
   - Triage notes

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys (GITHUB_TOKEN for real issues)

# Triaging from URL
python agent.py --issue-url https://github.com/owner/repo/issues/123

# Triaging from title/body
python agent.py --title "Login fails on mobile Safari" --body "When I try to login..."

# With existing labels
python agent.py --title "Bug" --body "Details" --labels "bug,frontend"

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --title "Bug" --body "Details"

# JSON output
python agent.py --issue-url https://github.com/owner/repo/issues/123 --json
```

---

## Configuration

| Env Var | Required | Default | Description |
|---------|----------|---------|-------------|
| `GITHUB_TOKEN` | No | - | GitHub personal access token (for fetching private issues) |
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
| `--issue-url` | | GitHub issue URL |
| `--title` | | Issue title (use with --body) |
| `--body` | | Issue body text |
| `--labels` | | Comma-separated existing labels |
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
# From GitHub URL
python agent.py --issue-url https://github.com/owner/repo/issues/123

# From title/body
python agent.py --title "Login fails" --body "User cannot login on Safari"

# With labels
python agent.py --title "Bug" --body "Details" --labels "bug,frontend"

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --title "Bug" --body "Details"
```

---

## Sample Output

```
$ python agent.py --title "Login fails on mobile Safari" --body "When I try to login on iOS Safari, the page redirects to a blank screen."

============================================================
TRIAGE REPORT
============================================================
🔴 Severity: HIGH (Priority: 8/10)
📁 Category: bug
👤 Assignee: frontend team
🏷️  Labels: bug, frontend, mobile, safari, regression
📝 Summary: Login fails on iOS Safari with blank screen redirect
❓ Needs more info: No
🔍 Reproduction clear: Yes

💭 Notes: Issue affects mobile Safari specifically, suggesting a browser compatibility issue. Reproduction steps are clear. Recommend assigning to frontend team for Safari-specific debugging. Priority high due to user-facing login blocker.
```

---

## Architecture

```
Input (URL or title/body) 
    → [Fetch Node] → GitHub API (if URL)
    → [Triage Node] → LLM → Structured JSON
    → [Format Node] → Display Output
```

### Graph Nodes

| Node | Description |
|------|-------------|
| `triage` | LLM analyzes issue and produces JSON triage result |
| `format` | Formats output for display |

### State Schema

```python
class TriageState(TypedDict):
    messages: Annotated[list, add_messages]
    title: str
    body: str
    labels: list[str]
    triage_result: dict
```

---

## Extending

### Custom Triage Fields

```python
CUSTOM_TRIAGE_PROMPT = TRIAGE_PROMPT + """
Also include:
- "estimated_fix_time": "hours|days|weeks"
- "related_components": ["component1", "component2"]
"""
```

### Add Custom Labels

```python
def map_state_to_output(self, state: dict) -> AgentOutput:
    result = state.get("triage_result", {})
    # Add team-specific labels
    if result.get("category") == "security":
        result["labels"].append("security-audit")
    return super().map_state_to_output(state)
```

### Webhook Integration

Add GitHub webhook handler to auto-triage new issues.

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --title "test bug" --body "details" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys and tokens automatically redacted from logs
- **Input validation**: Issue content length limited (default 100k chars)
- **GitHub token**: Optional, only needed for private repos
- **No code execution**: Only LLM analysis of text
- **Rate limiting**: Respects GitHub API rate limits