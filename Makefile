# Makefile for 500-AI-Agents-Projects
# Common development tasks

.PHONY: help install install-dev test test-all lint type-check security smoke generate-readme clean

# Default target
help:
	@echo "500-AI-Agents-Projects - Development Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install        Install all agent dependencies"
	@echo "  make install-dev    Install with dev dependencies"
	@echo ""
	@echo "Testing:"
	@echo "  make test           Run tests for changed agents"
	@echo "  make test-all       Run all tests across all agents"
	@echo "  make smoke          Run smoke tests (--help) on all agents"
	@echo ""
	@echo "Code Quality:"
	@echo "  make lint           Run ruff linter"
	@echo "  make type-check     Run mypy type checker"
	@echo "  make security       Run bandit security scan"
	@echo "  make audit          Run pip-audit on dependencies"
	@echo ""
	@echo "Documentation:"
	@echo "  make generate-readme  Regenerate agents/README.md from metadata.yaml"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean          Remove build artifacts and caches"

# Installation
install:
	@echo "Installing base dependencies..."
	pip install -r requirements-base.txt
	@echo "Installing shared package..."
	pip install -e ./shared
	@echo "Installing agent dependencies..."
	@for dir in agents/*/; do \
		if [ -f "$$dir/requirements.txt" ]; then \
			echo "Installing $$dir..."; \
			pip install -r "$$dir/requirements.txt"; \
		fi; \
	done
	@echo "Installing course dependencies..."
	@for dir in crewai_mcp_course/lesson_*/; do \
		if [ -f "$$dir/requirements.txt" ]; then \
			echo "Installing $$dir..."; \
			pip install -r "$$dir/requirements.txt"; \
		fi; \
	done

install-dev: install
	pip install -e ".[dev]"

# Testing
test:
	@echo "Running tests for all agents with tests..."
	@for dir in agents/*/; do \
		if [ -d "$$dir/tests" ]; then \
			echo "Testing $$dir..."; \
			cd "$$dir" && python -m pytest tests/ -v --tb=short && cd ../..; \
		fi; \
	done

test-all: test
	@echo "Running tests for course lessons..."
	@for dir in crewai_mcp_course/lesson_*/; do \
		if [ -d "$$dir/tests" ]; then \
			echo "Testing $$dir..."; \
			cd "$$dir" && python -m pytest tests/ -v --tb=short && cd ../..; \
		fi; \
	done
	@echo "Running shared tests..."
	cd shared && python -m pytest tests/ -v --tb=short && cd ..

test-shared:
	cd shared && python -m pytest tests/ -v --tb=short

# Smoke tests (quick verification)
smoke:
	@echo "Running smoke tests on all agents..."
	@for dir in agents/*/; do \
		echo "Testing $$dir..."; \
		cd "$$dir" && python agent.py --help > /dev/null && echo "  ✓ CLI works" && cd ../..; \
	done
	@echo "All smoke tests passed!"

smoke-course:
	@echo "Running smoke tests on course lessons..."
	@for dir in crewai_mcp_course/lesson_*/; do \
		echo "Testing $$dir..."; \
		cd "$$dir" && python agent.py --help > /dev/null && echo "  ✓ CLI works" && cd ../..; \
	done

# Code Quality
lint:
	ruff check agents/ shared/ crewai_mcp_course/

lint-fix:
	ruff check agents/ shared/ crewai_mcp_course/ --fix

type-check:
	mypy agents/ shared/ crewai_mcp_course/

security:
	bandit -r agents/ shared/ crewai_mcp_course/

audit:
	pip-audit -r requirements-base.txt
	@for dir in agents/*/; do \
		if [ -f "$$dir/requirements.txt" ]; then \
			pip-audit -r "$$dir/requirements.txt"; \
		fi; \
	done

# Documentation
generate-readme:
	@echo "Generating agents/README.md from metadata.yaml..."
	@python scripts/generate_agents_readme.py

# Cleanup
clean:
	@echo "Cleaning build artifacts..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name ".coverage" -delete
	rm -rf .coverage htmlcov/ 2>/dev/null || true
	rm -rf shared/dist/ shared/build/ shared/*.egg-info/ 2>/dev/null || true

# Quick agent test (for development)
test-agent:
	@if [ -z "$(AGENT)" ]; then \
		echo "Usage: make test-agent AGENT=01-web-research-agent"; \
		exit 1; \
	fi
	@echo "Testing agent: $(AGENT)"
	cd agents/$(AGENT) && python -m pytest tests/ -v --tb=short && cd ../..

# Run single agent
run-agent:
	@if [ -z "$(AGENT)" ]; then \
		echo "Usage: make run-agent AGENT=01-web-research-agent QUERY='your query'"; \
		exit 1; \
	fi
	cd agents/$(AGENT) && python agent.py --query "$(QUERY)" && cd ../..

# Format code
format:
	ruff format agents/ shared/ crewai_mcp_course/

# Check formatting
format-check:
	ruff format --check agents/ shared/ crewai_mcp_course/