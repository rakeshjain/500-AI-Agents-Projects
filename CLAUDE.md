# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**500-AI-Agents-Projects** — A curated collection of 500+ AI agent projects, tutorials, and working implementations spanning major frameworks (LangGraph, CrewAI, AutoGen, Agno, LlamaIndex) and industries (Healthcare, Finance, Education, Cybersecurity, etc.).

This is a **reference/catalog repository**, not a monorepo. Each agent in `agents/` is self-contained with its own dependencies, entrypoint, and configuration.

**New**: Shared core library (`shared/agent_core`) provides standardized base classes, configuration, CLI, logging, validation, telemetry, and framework adapters for consistent agent development.

---

## Common Development Commands

### Running an Agent
```bash
cd agents/<agent-name>
pip install -r requirements.txt
cp .env.example .env   # add your API keys
python agent.py
```

### Using Shared Core (Recommended)
```bash
# Install shared core
pip install -e ./shared

# Agents can now import from agent_core
from agent_core import BaseAgent, AgentConfig, get_llm, create_cli
```

### Course Examples (CrewAI + MCP)
```bash
cd crewai_mcp_course/lesson_01
pip install -r requirements.txt
cp .env.example .env
python agent.py
```

### Using Makefile
```bash
make install          # Install all dependencies
make test             # Run all tests
make lint             # Run ruff linter
make type-check       # Run mypy
make security         # Run bandit security scan
make smoke            # Quick CLI verification on all agents
make generate-readme  # Regenerate agents/README.md from metadata.yaml
```

### Using uv (faster)
```bash
uv venv
source .venv/bin/activate
uv pip install -r agents/01-web-research-agent/requirements.txt
```

---

## Architecture & Structure

### Repository Layout
```
500-AI-Agents-Projects/
├── agents/                    # 21 self-contained agent implementations
│   ├── NN-agent-name/        # Each agent: agent.py, requirements.txt, .env.example, README.md, metadata.yaml
│   └── README.md             # Auto-generated index table (run: make generate-readme)
├── crewai_mcp_course/        # 3-lesson course on CrewAI + FastMCP
│   ├── lesson_01/            # Basic CrewAI agent
│   ├── lesson_02/            # MCP server integration
│   └── lesson_03/            # Multi-agent workflows with MCP
├── shared/                   # Shared core library (NEW)
│   ├── pyproject.toml
│   ├── src/agent_core/       # Core package
│   │   ├── config.py         # Centralized configuration (pydantic-settings)
│   │   ├── base_agent.py     # Abstract BaseAgent + AgentInput/Output
│   │   ├── cli.py            # Standardized Typer CLI factory
│   │   ├── logging.py        # Structured logging with secret redaction
│   │   ├── errors.py         # Custom exceptions (AgentError, ValidationError, etc.)
│   │   ├── validation.py     # Input validation utilities
│   │   ├── llm.py            # Multi-provider LLM abstraction (OpenAI, Anthropic, Google, Ollama)
│   │   ├── telemetry.py      # OpenTelemetry tracing & metrics
│   │   ├── utils.py          # Common helpers (redaction, timing, env loading)
│   │   └── adapters/         # Framework adapters
│   │       ├── langgraph_adapter.py
│   │       ├── crewai_adapter.py
│   │       ├── langchain_adapter.py
│   │       └── llamaindex_adapter.py
│   └── tests/                # Shared test utilities
│       ├── mock_llm.py       # Deterministic LLM mock
│       ├── test_helpers.py   # Assertion helpers
│       └── fixtures.py       # Sample queries, contexts, outputs
├── scripts/                  # Utility scripts
│   ├── generate_agents_readme.py
│   └── star-history.mjs
├── requirements-base.txt     # Base dependencies for all agents
├── pyproject.toml            # Workspace config (ruff, mypy, pytest, bandit)
├── Makefile                  # Common development tasks
├── CONTRIBUTION.md           # Detailed contribution guidelines
└── README.md                 # Main documentation with framework/industry tables
```

### Shared Core Package (`shared/agent_core`)

**Key Components:**

| Module | Purpose |
|--------|---------|
| `config.py` | `AgentConfig` - pydantic-settings with `AGENT_` env prefix, `LLMProvider` enum |
| `base_agent.py` | `BaseAgent` abstract class, `AgentInput`/`AgentOutput` dataclasses, `FrameworkAgent` base |
| `cli.py` | `create_cli()` - factory for standardized Typer CLI with `--model`, `--provider`, `--json`, etc. |
| `logging.py` | `get_logger()`, `setup_logging()` with Rich handler + secret redaction |
| `errors.py` | `AgentError`, `ValidationError`, `ConfigurationError`, `ProviderError`, `SecurityError` |
| `validation.py` | `ValidationResult`, `validate_agent_input()`, validators for strings, dicts, emails, URLs |
| `llm.py` | `get_llm()` - multi-provider factory (OpenAI, Anthropic, Google, Ollama) |
| `telemetry.py` | `setup_telemetry()`, `trace_agent_call()`, `record_metric()` for OpenTelemetry |
| `utils.py` | `redact_secrets()`, `Timer`, `load_env()`, `chunk_text()`, `hash_content()` |
| `adapters/` | `LangGraphAdapter`, `CrewAIAdapter`, `LangChainAdapter`, `LlamaIndexAdapter` |

**Usage in Agents:**
```python
from agent_core import BaseAgent, AgentConfig, get_llm, create_cli
from agent_core.adapters import LangGraphAdapter

class MyAgent(LangGraphAdapter):
    name = "My Agent"
    description = "Does something useful"
    
    @property
    def state_schema(self):
        class State(TypedDict):
            query: str
            result: str
        return State
    
    def build_graph(self):
        # ... build StateGraph
        return graph.compile()
    
    def map_input_to_state(self, input):
        return {"query": input.query}
    
    def map_state_to_output(self, state):
        return AgentOutput(result=state["result"])

# Standard CLI
app = create_cli(MyAgent)
if __name__ == "__main__":
    app()
```

### Agent Folder Requirements (from CONTRIBUTION.md)
Each agent in `agents/` must have exactly 5 files:
- `agent.py` — runnable entrypoint (runs end-to-end in <10 min)
- `requirements.txt` — pinned versions (should extend `requirements-base.txt`)
- `.env.example` — all env vars with placeholders (no real keys)
- `README.md` — what it does, quick start, sample output, runtime
- `metadata.yaml` — schema:
  ```yaml
  title: web-research-agent
  description: Searches the web for a topic and synthesizes a structured research report
  author: your-github-username
  language: python
  framework: langgraph | crewai | autogen | agno | llamaindex | other
  tags: [research, web-search, rag, langgraph]
  industry: general
  difficulty: beginner | intermediate | advanced
  llm: gpt-4o-mini
  entrypoint: agent.py
  requirements: requirements.txt
  ```

### Frameworks Used Across Agents
| Framework | Agents Using It |
|-----------|-----------------|
| LangGraph | 01, 07, 13, 19 |
| LangChain | 02, 04, 06, 08, 09, 10, 11, 15, 16, 17, 20 |
| CrewAI | 05, 12, 14, 18 |
| LlamaIndex | 03 |
| Multiple | Various |

---

## Key Files to Know

- **README.md** — Main entry point with framework comparison table, industry use cases, and navigation
- **CONTRIBUTION.md** — Strict requirements for adding new agents (folder structure, metadata, reproducibility)
- **agents/README.md** — Auto-generated index table (run `make generate-readme`)
- **crewai_mcp_course/README.md** — Course structure and setup instructions
- **shared/src/agent_core/** — Shared core library (NEW)
- **requirements-base.txt** — Base dependencies for all agents
- **pyproject.toml** — Workspace config for ruff, mypy, pytest, bandit
- **Makefile** — Common development tasks

---

## Development Workflow

### Adding a New Agent
1. Create folder: `agents/NN-agent-name/` (next sequential number)
2. Copy structure from `agents/01-web-research-agent/`
3. Implement `agent.py` using `shared/agent_core` (inherit from `BaseAgent` or use adapters)
4. Pin dependencies in `requirements.txt` (extend `requirements-base.txt`)
5. Add `.env.example` with all required vars (use `AGENT_` prefix for config)
6. Write `README.md` with sample output (follow template in CONTRIBUTION.md)
7. Create `metadata.yaml` following schema
8. Run `make generate-readme` to update index
9. Open PR with `feat/agent-name` branch

### Code Style
- Python: PEP 8, type hints required (Python 3.10+)
- Use `shared/agent_core` for all new agents — no duplicated boilerplate
- Standard CLI via `create_cli()` — consistent flags across agents
- Structured logging via `get_logger()` — automatic secret redaction
- Fail-closed error handling via `BaseAgent.execute()`
- Input validation via `validate_agent_input()`
- Multi-provider LLM via `get_llm(config)` — supports OpenAI, Anthropic, Google, Ollama

### Configuration (AgentConfig)
All settings via `AGENT_` env prefix:
```bash
AGENT_PROVIDER=openai          # openai|anthropic|google|ollama
AGENT_DEFAULT_MODEL=gpt-4o-mini
AGENT_TEMPERATURE=0.0
AGENT_MAX_TOKENS=4096
AGENT_OPENAI_API_KEY=sk-...
AGENT_ANTHROPIC_API_KEY=sk-ant-...
AGENT_GOOGLE_API_KEY=...
AGENT_OLLAMA_BASE_URL=http://localhost:11434
AGENT_ENABLE_TELEMETRY=false
AGENT_OTLP_ENDPOINT=http://localhost:4317
AGENT_LOG_LEVEL=INFO
AGENT_FAIL_CLOSED_ON_ERROR=true
AGENT_REDACT_SECRETS_IN_LOGS=true
```

### Testing
- Shared test utilities in `shared/tests/`: `MockLLM`, `assert_agent_output()`, fixtures
- Each agent should have `tests/` with `test_agent.py` (unit tests with mocked LLMs)
- Run `make test` for all tests, `make smoke` for quick CLI verification
- CI runs: `ruff`, `mypy`, `bandit`, `pytest`, `pip-audit`

---

## Environment Variables
- Never commit `.env` files (in `.gitignore`)
- Each agent documents its required vars in `.env.example`
- **Standard config vars** (via `AGENT_` prefix): See Configuration section above
- **Provider-specific keys**: `AGENT_OPENAI_API_KEY`, `AGENT_ANTHROPIC_API_KEY`, `AGENT_GOOGLE_API_KEY`
- **Common agent-specific vars**: `TAVILY_API_KEY`, `MCP_SERVER_URL`, `GITHUB_TOKEN`, etc.

---

## Security
- No secrets in repo — enforced by CONTRIBUTION.md checklist
- `.env.example` files use placeholder values only
- Large models/datasets hosted externally with download scripts
- **Fail-closed by default**: `AgentConfig.fail_closed_on_error=true` redacts output on errors
- **Secret redaction in logs**: `AgentConfig.redact_secrets_in_logs=true` (default)
- **Input validation**: All agents validate via `validate_agent_input()` with max length limits

---

## Observability (OpenTelemetry)
- Enable with `AGENT_ENABLE_TELEMETRY=true`
- Configure OTLP endpoint: `AGENT_OTLP_ENDPOINT=http://localhost:4317`
- Automatic tracing via `@trace_agent_call("agent-name")` decorator
- Metrics: `record_latency()`, `increment_counter()`, `record_metric()`
- Spans include: agent name, method, provider, model, token usage, latency

---

## Refactoring Status (Phase 1 Complete)

**Completed (Phase 1 - Foundation):**
- ✅ `shared/agent_core/` package with all core modules
- ✅ `requirements-base.txt` with pinned dependencies
- ✅ `pyproject.toml` workspace config (ruff, mypy, pytest, bandit)
- ✅ `Makefile` with common dev tasks
- ✅ `scripts/generate_agents_readme.py` auto-generates index
- ✅ All 21 agents' metadata indexed in `agents/README.md`

**Next Phases:**
- Phase 2: Refactor first agent (01-web-research-agent) to use shared core
- Phase 3: Refactor remaining 20 agents one per PR
- Phase 4: Add tests using `shared/tests` utilities
- Phase 5: Update all READMEs to standard template
- Phase 6: Align course lessons with shared core
- Phase 7: Add CI workflow (`.github/workflows/ci.yml`)