#!/usr/bin/env python3
"""
Generate agents/README.md from metadata.yaml files.

This script reads all agent metadata.yaml files and generates
the index table in agents/README.md.
"""

import yaml
import os
from pathlib import Path
from datetime import datetime


AGENTS_DIR = Path("agents")
README_PATH = AGENTS_DIR / "README.md"
TEMPLATE_PATH = AGENTS_DIR / "README.md.template"


# Framework icons
FRAMEWORK_ICONS = {
    "langgraph": "🔗",
    "langchain": "🦜",
    "crewai": "👥",
    "autogen": "🤖",
    "agno": "⚡",
    "llamaindex": "📚",
    "other": "📦",
}

# Difficulty stars
DIFFICULTY_STARS = {
    "beginner": "⭐",
    "intermediate": "⭐⭐",
    "advanced": "⭐⭐⭐",
}


def load_agent_metadata(agent_dir: Path) -> dict | None:
    """Load metadata.yaml from agent directory."""
    metadata_path = agent_dir / "metadata.yaml"
    if not metadata_path.exists():
        return None
    try:
        with open(metadata_path) as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"Warning: Failed to load {metadata_path}: {e}")
        return None


def get_agent_dirs() -> list[Path]:
    """Get sorted list of agent directories."""
    dirs = []
    for d in AGENTS_DIR.iterdir():
        if d.is_dir() and d.name[0].isdigit():
            dirs.append(d)
    return sorted(dirs, key=lambda x: x.name)


def generate_table_row(metadata: dict, agent_dir: Path) -> str:
    """Generate a markdown table row for an agent."""
    number = agent_dir.name.split("-")[0]
    title = metadata.get("title", "Unknown")
    framework = metadata.get("framework", "other").lower()
    llm = metadata.get("llm", "N/A")
    industry = metadata.get("industry", "general")
    difficulty = metadata.get("difficulty", "intermediate")

    framework_icon = FRAMEWORK_ICONS.get(framework, "📦")
    difficulty_stars = DIFFICULTY_STARS.get(difficulty, "⭐⭐")

    # Description (truncated)
    description = metadata.get("description", "")
    if len(description) > 60:
        description = description[:57] + "..."

    # Link to agent folder
    link = f"[{title}]({agent_dir.name}/)"

    return f"| {number} | {link} | {framework_icon} {framework.title()} | {llm} | {industry.title()} | {difficulty_stars} |"


def generate_readme():
    """Generate the agents README.md."""
    agent_dirs = get_agent_dirs()

    # Table header
    table_lines = [
        "| # | Agent | Framework | LLM | Industry | Difficulty |",
        "|---|---|---|---|---|---|",
    ]

    # Table rows
    for agent_dir in agent_dirs:
        metadata = load_agent_metadata(agent_dir)
        if metadata:
            table_lines.append(generate_table_row(metadata, agent_dir))

    table_content = "\n".join(table_lines)

    # Generate full README
    readme_content = f"""# Agents — Working Implementations

Each folder is a self-contained, runnable AI agent. No monorepo setup needed.

## Quick Start

```bash
cd agents/<agent-name>
pip install -r requirements.txt
cp .env.example .env   # fill in your API keys
python agent.py
```

## Agent Index

{table_content}

---

*Generated on {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")} from metadata.yaml files.*
*Total agents: {len(agent_dirs)}*
"""

    # Write to file
    with open(README_PATH, "w") as f:
        f.write(readme_content)

    print(f"Generated {README_PATH} with {len(agent_dirs)} agents")


if __name__ == "__main__":
    generate_readme()