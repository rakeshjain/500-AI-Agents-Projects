# Agents — Working Implementations

Each folder is a self-contained, runnable AI agent. No monorepo setup needed.

## Quick Start

```bash
cd agents/<agent-name>
pip install -r requirements.txt
cp .env.example .env   # fill in your API keys
python agent.py
```

## Agent Index

| # | Agent | Framework | LLM | Industry | Difficulty |
|---|---|---|---|---|---|
| 01 | [web-research-agent](01-web-research-agent/) | 🔗 Langgraph | gpt-4o-mini | General | ⭐⭐ |
| 02 | [code-review-agent](02-code-review-agent/) | 🦜 Langchain | gpt-4o | Software-Development | ⭐ |
| 03 | [pdf-qa-agent](03-pdf-qa-agent/) | 📚 Llamaindex | gpt-4o-mini | Research | ⭐ |
| 04 | [sql-query-agent](04-sql-query-agent/) | 🦜 Langchain | gpt-4o-mini | Data-Analytics | ⭐⭐ |
| 05 | [email-drafting-agent](05-email-drafting-agent/) | 👥 Crewai | gpt-4o-mini | Communication | ⭐ |
| 06 | [news-summarizer-agent](06-news-summarizer-agent/) | 🦜 Langchain | gpt-4o-mini | Media | ⭐ |
| 07 | [github-issue-triager](07-github-issue-triager/) | 🦜 Langchain | gpt-4o-mini | Software-Development | ⭐⭐ |
| 08 | [data-analysis-agent](08-data-analysis-agent/) | 🦜 Langchain | gpt-4o | Analytics | ⭐⭐ |
| 09 | [resume-parser-agent](09-resume-parser-agent/) | 🦜 Langchain | gpt-4o-mini | Human-Resources | ⭐ |
| 10 | [meeting-notes-agent](10-meeting-notes-agent/) | 🦜 Langchain | gpt-4o-mini | Productivity | ⭐ |
| 11 | [stock-research-agent](11-stock-research-agent/) | 🦜 Langchain | gpt-4o-mini | Finance | ⭐⭐ |
| 12 | [travel-planner-agent](12-travel-planner-agent/) | 👥 Crewai | gpt-4o-mini | Travel | ⭐⭐ |
| 13 | [customer-support-agent](13-customer-support-agent/) | 🔗 Langgraph | gpt-4o-mini | Customer-Service | ⭐⭐⭐ |
| 14 | [social-media-content-agent](14-social-media-agent/) | 👥 Crewai | gpt-4o-mini | Marketing | ⭐ |
| 15 | [unit-test-generator-agent](15-unit-test-generator/) | 🦜 Langchain | gpt-4o | Software-Development | ⭐⭐ |
| 16 | [documentation-writer-agent](16-documentation-writer/) | 🦜 Langchain | gpt-4o | Software-Development | ⭐⭐ |
| 17 | [recipe-recommendation-agent](17-recipe-agent/) | 🦜 Langchain | gpt-4o-mini | Food | ⭐ |
| 18 | [job-application-agent](18-job-application-agent/) | 👥 Crewai | gpt-4o-mini | Human-Resources | ⭐⭐ |
| 19 | [competitive-analysis-agent](19-competitive-analysis-agent/) | 🔗 Langgraph | gpt-4o | Business | ⭐⭐⭐ |
| 20 | [multi-agent-debate-system](20-multi-agent-debate/) | 🦜 Langchain | gpt-4o | Research | ⭐⭐⭐ |
| 21 | [pii-sanitization-agent](21-pii-sanitization-agent/) | 📦 Other | none | General | ⭐ |

---

*Generated on 2026-12-15 22:48:56 UTC from metadata.yaml files.*
*Total agents: 21*
