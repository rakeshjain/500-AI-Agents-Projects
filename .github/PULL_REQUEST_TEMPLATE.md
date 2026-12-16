## Summary
Short description of change

## Type of Change
- [ ] New agent (feat/)
- [ ] Bug fix (fix/)
- [ ] Documentation (docs/)
- [ ] Refactor (refactor/)
- [ ] Test (test/)
- [ ] Chore (chore/)

## How to run
1. `pip install -r ../../requirements-base.txt -r requirements.txt`
2. `cp .env.example .env` (add your API keys)
3. `python agent.py --query "test query"`

## Testing
- [ ] Unit tests pass (`pytest tests/`)
- [ ] Smoke test passes (`python agent.py --help`)
- [ ] Lint passes (`ruff check .`)
- [ ] Type check passes (`mypy .`)

## Checklist
- [ ] Uses `shared/agent_core` (adapter pattern)
- [ ] `requirements.txt` extends `requirements-base.txt` (agent-specific deps only)
- [ ] `.env.example` uses `AGENT_` prefix for config vars
- [ ] `README.md` follows standard template
- [ ] `metadata.yaml` has correct schema
- [ ] Unit tests in `tests/` using `shared/tests` utilities (`MockLLM`, `assert_agent_output`)
- [ ] `make generate-readme` run and committed
- [ ] No secrets or private data included
- [ ] Signed-off commits (`git commit -s`)

## Related Issues
Closes #...