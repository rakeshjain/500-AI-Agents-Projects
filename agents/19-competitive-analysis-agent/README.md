# Competitive Analysis Agent

A LangGraph multi-step agent that analyzes competitors and generates strategic positioning recommendations.

**Framework**: LangGraph  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. **Identifies Competitors** - Lists 5 main competitors for the given company/industry
2. **Analyzes Competitors** - For each competitor, provides:
   - Main products
   - Top 2 strengths
   - Top 2 weaknesses
   - Pricing model
   - Target market
3. **Generates Strategic Report** - Produces comprehensive report with:
   - Executive Summary (3 sentences)
   - Competitive Landscape Table (company, strength, weakness, price)
   - Market Gaps & Opportunities (3 bullets)
   - Strategic Recommendations (5 action items)
   - Threat Assessment (High/Medium/Low per competitor)

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Analyze a company
python agent.py --company "Notion" --industry "productivity software"

# Custom company and industry
python agent.py --company "Slack" --industry "team communication"

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --company "Zoom" --industry "video conferencing"

# JSON output
python agent.py --company "Notion" --json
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
| `--company` | `-c` | Company to analyze (default: Notion) |
| `--industry` | `-i` | Industry (default: productivity and collaboration software) |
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
# Default analysis (Notion)
python agent.py

# Custom company
python agent.py --company "Slack" --industry "team communication"

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --company "Zoom" --industry "video conferencing"
```

---

## Sample Output

```
🏢 Competitors identified: Obsidian, Roam Research, Evernote, Microsoft OneNote, ClickUp

============================================================
COMPETITIVE ANALYSIS REPORT
============================================================

## Executive Summary
Notion dominates the all-in-one workspace market with its flexible block-based approach. Key competitors differentiate through specialized features: Obsidian for local-first knowledge management, Roam for networked thought, Evernote for legacy note-taking, OneNote for Office integration, and ClickUp for project management hybrid.

## Competitive Landscape

| Company | Strength | Weakness | Price |
|---------|----------|----------|-------|
| Obsidian | Local-first, plugin ecosystem | No native collaboration | Free / $8/mo sync |
| Roam Research | Networked thought, daily notes | Steep learning curve | $15/mo |
| Evernote | OCR, web clipper | Slow, legacy architecture | Free / $10/mo |
| OneNote | Office integration, freeform canvas | Cluttered UI, sync issues | Free with Office |
| ClickUp | All-in-one PM, customizable | Overwhelming features | Free / $7/mo |

## Market Gaps & Opportunities
- **Collaborative knowledge graphs** - No competitor combines bidirectional linking with real-time collaboration
- **AI-powered content generation** - Opportunity for auto-summarization, template generation, knowledge extraction
- **Offline-first mobile experience** - Underserved for team collaboration

## Strategic Recommendations for Notion
1. **Launch native collaboration in Obsidian-style local-first mode** - Capture privacy-conscious teams
2. **Integrate AI knowledge assistant** - Auto-summarize, extract action items, generate templates
3. **Build bidirectional linking with visual graph** - Compete directly with Obsidian/Roam
4. **Develop offline-first mobile apps** - Capture traveling professionals
4. **Create enterprise admin controls** - Advanced permissions, audit logs, SSO/SCIM

## Threat Assessment
- Obsidian: **Medium** - Strong community, but no native collaboration limits enterprise appeal
- Roam Research: **Low** - Niche audience, high learning curve limits growth
- Evernote: **Low** - Declining user base, technical debt
- OneNote: **Medium** - Bundled with Office, but limited innovation
- ClickUp: **High** - Aggressive feature expansion, targets same "all-in-one" market
```

---

## Architecture

```
Company + Industry Input
    → [Identify Node] → 5 Competitors
    → [Analyze Node] → Per-competitor Analysis (parallel)
    → [Report Node] → Strategic Report
```

### Graph Nodes

| Node | Description |
|------|-------------|
| `identify` | Lists 5 main competitors via LLM |
| `analyze` | Analyzes each competitor (strengths, weaknesses, pricing, target market) |
| `report` | Generates strategic report with table, gaps, recommendations, threat assessment |

### State Schema

```python
class AnalysisState(TypedDict):
    messages: Annotated[list, add_messages]
    company: str
    industry: str
    competitors: list[str]
    competitor_analyses: dict[str, str]
    final_report: str
```

---

## Extending

### Add Financial Data

```python
def enrich_with_financials(competitors):
    """Add revenue, funding, valuation data."""
    # Integrate with Crunchbase, PitchBook APIs
    ...
```

### Add Feature Comparison Matrix

```python
def generate_feature_matrix(company, competitors):
    """Create detailed feature-by-feature comparison."""
    features = ["real-time collab", "offline", "AI", "API", "mobile"]
    # Build matrix
    ...
```

### Add Market Share Data

```python
def enrich_with_market_share(competitors):
    """Add market share estimates."""
    # Integrate with G2, Capterra, SimilarWeb
    ...
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --company "Test" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Company/industry length limited (default 100k chars)
- **No external API calls**: Only LLM API calls (no real market data APIs)