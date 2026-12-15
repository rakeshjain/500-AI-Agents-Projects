# Fix README accuracy + broken agent imports

Branch: `fix/readme-accuracy-and-agent-imports`

## 1. Code fixes (blocking — 10 agents crashed on import)

`scripts/update_agents.py` inserted `PROJECT_ROOT = Path(...)` without adding
`import sys` / `from pathlib import Path`. Confirmed `NameError` on agent 07.

- [x] 07-github-issue-triager — add `import sys`, `from pathlib import Path`
- [x] 09-resume-parser-agent — add `import sys`, `from pathlib import Path`
- [x] 10-meeting-notes-agent — add `import sys`, `from pathlib import Path`
- [x] 13-customer-support-agent — add `import sys`
- [x] 15-unit-test-generator — add `import sys`, `from pathlib import Path`
- [x] 16-documentation-writer — add `import sys`, `from pathlib import Path`
- [x] 17-recipe-agent — add `import sys`, `from pathlib import Path`
- [x] 18-job-application-agent — add `import sys`, `from pathlib import Path`
- [x] 19-competitive-analysis-agent — add `import sys`, `from pathlib import Path`
- [x] 20-multi-agent-debate — add `import sys`, `from pathlib import Path`
- [x] Fix agent 01 dead `--provider`/`--model` args (parsed, never used)
- [x] Add `langchain-anthropic==0.2.0` to the 19 LLM-backed agents' requirements
- [x] Add `llama-index-llms-langchain==0.4.2` to agent 03 (LlamaIndex needs it to
      wrap the shared LangChain client)
- [x] Fix `scripts/update_agents.py` to emit the imports it relies on
- [x] Verify all 21 agents import cleanly

## 2. README corrections (root `README.md`)

- [x] "500+" claim → actual counts (21 runnable agents, 112 external use cases,
      3 course lessons)
- [x] CLI overrides → only agents 01 and 03 support them
- [x] "All agents use `create_llm`" → exclude agent 21 (no LLM) and the course
- [x] Anthropic provider → flag the extra dependency
- [x] "Self-contained" → note the shared root `config.py`
- [x] Document the `web/` React atlas (GitHub Pages) — was missing
- [x] Document `scripts/` (update_agents.py, star-history.mjs)
- [x] Note that `crewai_mcp_course/` does not use the shared config
- [x] Document the OpenAI-only embeddings caveat (agents 03, 13)
- [x] Add a Runnable Agents table

## 3. `agents/README.md` index table

- [x] Fix framework for 07 (LangGraph → LangChain)
- [x] Fix LLM column to match `metadata.yaml` (19 rows wrong)
- [x] Fix difficulty for 02, 03, 10
- [x] Add row for agent 21 (PII sanitization)
- [x] Fix Quick Start to include the root `.env` step
- [x] Add the shared-config snippet for contributors

## 4. Agent docstrings claiming the wrong framework

- [x] 06 — "using AutoGen" → LangChain
- [x] 07 — "using LangGraph" → LangChain
- [x] 11 — "using Agno" → LangChain
- [x] 17 — "Agno-style" → LangChain
- [x] 20 — "AutoGen-style" → LangChain

## 5. Config surface

- [x] Rewrite the 20 agent `.env.example` files to list all 5 providers
- [x] Add `.gitignore` (SECURITY.md claimed `.env` was gitignored — it was not)

## 6. Web atlas

- [x] Drop the stale "500+" claim from `web/src/App.jsx` and `web/index.html`

## 7. Verify

- [x] AST import check on every agent — no missing names
- [x] Every agent's `agent.py --help` runs (remaining failures are uninstalled
      third-party packages only, all declared in requirements.txt)
- [x] Every agent's requirements.txt covers all its third-party imports
- [x] All local README links resolve
- [x] README numeric claims verified against the repo
- [x] `agents/README.md` table verified against metadata.yaml AND the code
- [x] Config priority (root `.env` fallback, agent `.env` override) verified
- [x] markdownlint passes — 0 issues
- [x] Web atlas builds clean
- [x] No secrets in the diff
