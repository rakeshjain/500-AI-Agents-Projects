# Agents — Working Implementations

21 self-contained, runnable AI agents. Each folder has its own `requirements.txt`,
`.env.example`, `README.md`, and `metadata.yaml`.

Agents share the LLM configuration module at the repo root (`config.py`), so run them
from inside their own folder.

## Quick Start

```bash
# One-time: configure a provider for the whole repo
cd ..
cp .env.example .env
# Edit .env — set LLM_PROVIDER and the matching API key

# Then run any agent
cd agents/01-web-research-agent
pip install -r requirements.txt
python agent.py
```

An agent's own `.env` overrides the root one if you need different settings for a
single agent.

## Agent Index

| # | Agent | Framework | LLM | Industry | Difficulty |
|---|---|---|---|---|---|
| 01 | [Web Research Agent](01-web-research-agent/) | LangGraph | GPT-4o-mini | General | ⭐⭐ |
| 02 | [Code Review Agent](02-code-review-agent/) | LangChain | GPT-4o | Software Dev | ⭐ |
| 03 | [PDF Q&A Agent](03-pdf-qa-agent/) | LlamaIndex | GPT-4o-mini | Research | ⭐ |
| 04 | [SQL Query Agent](04-sql-query-agent/) | LangChain | GPT-4o-mini | Data | ⭐⭐ |
| 05 | [Email Drafting Agent](05-email-drafting-agent/) | CrewAI | GPT-4o-mini | Communication | ⭐ |
| 06 | [News Summarizer Agent](06-news-summarizer-agent/) | LangChain | GPT-4o-mini | Media | ⭐ |
| 07 | [GitHub Issue Triager](07-github-issue-triager/) | LangChain | GPT-4o-mini | DevOps | ⭐⭐ |
| 08 | [Data Analysis Agent](08-data-analysis-agent/) | LangChain | GPT-4o | Analytics | ⭐⭐ |
| 09 | [Resume Parser Agent](09-resume-parser-agent/) | LangChain | GPT-4o-mini | HR | ⭐ |
| 10 | [Meeting Notes Agent](10-meeting-notes-agent/) | LangChain | GPT-4o-mini | Productivity | ⭐ |
| 11 | [Stock Research Agent](11-stock-research-agent/) | LangChain | GPT-4o-mini | Finance | ⭐⭐ |
| 12 | [Travel Planner Agent](12-travel-planner-agent/) | CrewAI | GPT-4o-mini | Travel | ⭐⭐ |
| 13 | [Customer Support Agent](13-customer-support-agent/) | LangGraph + FAISS | GPT-4o-mini | Customer Service | ⭐⭐⭐ |
| 14 | [Social Media Content Agent](14-social-media-agent/) | CrewAI | GPT-4o-mini | Marketing | ⭐ |
| 15 | [Unit Test Generator Agent](15-unit-test-generator/) | LangChain | GPT-4o | Software Dev | ⭐⭐ |
| 16 | [Documentation Writer Agent](16-documentation-writer/) | LangChain | GPT-4o | Software Dev | ⭐⭐ |
| 17 | [Recipe Recommendation Agent](17-recipe-agent/) | LangChain | GPT-4o-mini | Food | ⭐ |
| 18 | [Job Application Agent](18-job-application-agent/) | CrewAI | GPT-4o-mini | HR | ⭐⭐ |
| 19 | [Competitive Analysis Agent](19-competitive-analysis-agent/) | LangGraph | GPT-4o | Business | ⭐⭐⭐ |
| 20 | [Multi-Agent Debate System](20-multi-agent-debate/) | LangChain | GPT-4o | Research | ⭐⭐⭐ |
| 21 | [PII Sanitization Agent](21-pii-sanitization-agent/) | None (REST API) | — | Privacy | ⭐ |

The **LLM** column shows the model each agent's `metadata.yaml` declares. Every
LLM-backed agent can run against any provider configured in `.env` — see the
[Configuration section](../README.md#-configuration-multi-provider-llm-support)
in the root README.

Agent 21 uses no LLM. It calls the TrustBoost REST API to redact PII before text
reaches a model.

## Adding Your Agent

1. Create a folder: `agents/NN-your-agent-name/`
2. Include: `agent.py`, `requirements.txt`, `.env.example`, `README.md`, `metadata.yaml`
3. Add a row to the table above and to the runnable-agents table in the root README
4. Open a PR following the [PR template](../.github/PULL_REQUEST_TEMPLATE.md)

If your agent uses an LLM, import the shared config rather than building a client
yourself:

```python
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import create_llm, set_agent_dir

set_agent_dir(Path(__file__).parent)

llm = create_llm(temperature=0)
```
