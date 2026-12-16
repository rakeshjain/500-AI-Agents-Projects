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
| 01 | [web-research-agent](01-web-research-agent/) | 🔗 LangGraph | multi-provider (openai, anthropic, google, ollama) | General | ⭐⭐ |
| 02 | [code-review-agent](02-code-review-agent/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Software-Development | ⭐ |
| 03 | [pdf-qa-agent](03-pdf-qa-agent/) | 📚 LlamaIndex | multi-provider (openai, anthropic, google, ollama) | Research | ⭐ |
| 04 | [sql-query-agent](04-sql-query-agent/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Data-Analytics | ⭐⭐ |
| 05 | [email-drafting-agent](05-email-drafting-agent/) | 👥 CrewAI | multi-provider (openai, anthropic, google, ollama) | Communication | ⭐ |
| 06 | [news-summarizer-agent](06-news-summarizer-agent/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Media | ⭐ |
| 07 | [github-issue-triager](07-github-issue-triager/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Software-Development | ⭐⭐ |
| 08 | [data-analysis-agent](08-data-analysis-agent/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Analytics | ⭐⭐ |
| 09 | [resume-parser-agent](09-resume-parser-agent/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Human-Resources | ⭐ |
| 10 | [meeting-notes-agent](10-meeting-notes-agent/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Productivity | ⭐ |
| 11 | [stock-research-agent](11-stock-research-agent/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Finance | ⭐⭐ |
| 12 | [travel-planner-agent](12-travel-planner-agent/) | 👥 CrewAI | multi-provider (openai, anthropic, google, ollama) | Travel | ⭐⭐ |
| 13 | [customer-support-agent](13-customer-support-agent/) | 🔗 LangGraph | multi-provider (openai, anthropic, google, ollama) | Customer-Service | ⭐⭐⭐ |
| 14 | [social-media-agent](14-social-media-agent/) | 👥 CrewAI | multi-provider (openai, anthropic, google, ollama) | Marketing | ⭐ |
| 15 | [unit-test-generator-agent](15-unit-test-generator/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Software-Development | ⭐⭐ |
| 16 | [documentation-writer-agent](16-documentation-writer/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Software-Development | ⭐⭐ |
| 17 | [recipe-agent](17-recipe-agent/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Food | ⭐ |
| 18 | [job-application-agent](18-job-application-agent/) | 👥 CrewAI | multi-provider (openai, anthropic, google, ollama) | Human-Resources | ⭐⭐ |
| 19 | [competitive-analysis-agent](19-competitive-analysis-agent/) | 🔗 LangGraph | multi-provider (openai, anthropic, google, ollama) | Business | ⭐⭐⭐ |
| 20 | [multi-agent-debate-agent](20-multi-agent-debate/) | 🦜 LangChain | multi-provider (openai, anthropic, google, ollama) | Research | ⭐⭐⭐ |
| 21 | [pii-sanitization-agent](21-pii-sanitization-agent/) | 📦 Custom | multi-provider (openai, anthropic, google, ollama) | General | ⭐ |

---

*Generated on 2026-12-16 from metadata.yaml files.*
*Total agents: 21*