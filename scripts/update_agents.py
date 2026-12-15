#!/usr/bin/env python3
"""
Update all agents to use the shared config module.
"""
import re
from pathlib import Path

AGENTS_DIR = Path(__file__).parent.parent / "agents"
PROJECT_ROOT = Path(__file__).parent.parent

CONFIG_SETUP = '''# Add project root to path for shared config
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import create_llm, set_agent_dir

# Load agent-specific .env (overrides root .env)
set_agent_dir(Path(__file__).parent)
load_dotenv()  # Also load any remaining env vars'''

REQUIRED_IMPORTS = ("import sys", "from pathlib import Path")


def ensure_imports(content: str) -> str:
    """Add `import sys` / `from pathlib import Path` if the file uses them without importing."""
    for statement in REQUIRED_IMPORTS:
        name = statement.split()[-1]
        if statement in content:
            continue
        # Only add when the name is actually referenced (NameError risk).
        if not re.search(rf"\b{name}\b", content):
            continue
        # Insert after the last top-level `import x` line.
        lines = content.split("\n")
        last_import = max(
            (i for i, line in enumerate(lines) if re.match(r"^import \w+", line)),
            default=None,
        )
        if last_import is None:
            continue
        lines.insert(last_import + 1, statement)
        content = "\n".join(lines)
    return content

def update_agent(agent_dir: Path):
    agent_file = agent_dir / "agent.py"
    if not agent_file.exists():
        return False
    
    content = agent_file.read_text()
    
    if "from config import create_llm" in content:
        print(f"  Already updated: {agent_dir.name}")
        return False
    
    if "from langchain_openai import ChatOpenAI" not in content:
        print(f"  No ChatOpenAI import: {agent_dir.name}")
        return False
    
    lines = content.split('\n')
    new_lines = []
    load_dotenv_found = False
    
    for line in lines:
        new_lines.append(line)
        if line.strip() == 'load_dotenv()' and not load_dotenv_found:
            new_lines.append('')
            new_lines.append(CONFIG_SETUP)
            load_dotenv_found = True
    
    content = '\n'.join(new_lines)
    content = ensure_imports(content)

    # Replace ChatOpenAI instantiation with create_llm
    content = re.sub(
        r'llm = ChatOpenAI\([^)]*model="[^"]+"[^)]*temperature=([\d.]+)[^)]*\)',
        r'llm = create_llm(temperature=\1)',
        content
    )
    
    # Remove the ChatOpenAI import
    content = content.replace('from langchain_openai import ChatOpenAI\n', '')
    content = content.replace('from langchain_openai import ChatOpenAI', '')
    
    # Clean up any double blank lines
    content = re.sub(r'\n\n\n+', '\n\n', content)
    
    agent_file.write_text(content)
    print(f"  Updated: {agent_dir.name}")
    return True

def main():
    updated = 0
    for agent_dir in sorted(AGENTS_DIR.iterdir()):
        if agent_dir.is_dir() and not agent_dir.name.startswith('.'):
            if update_agent(agent_dir):
                updated += 1
    
    print(f"\nUpdated {updated} agents")

if __name__ == "__main__":
    main()
