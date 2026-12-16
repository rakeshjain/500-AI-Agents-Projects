"""
Multi-Agent Debate System using LangChain orchestration.

Two AI agents debate a topic from opposing sides, moderated by a judge
who declares a winner and synthesizes the key arguments.

Usage:
    python agent.py --topic "AI will eliminate more jobs than it creates"
    python agent.py --topic "Remote work is better than office work" --rounds 3
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --topic "AI safety"
"""

import argparse
import json
import os
from typing import Any, List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda

from agent_core.adapters import LangChainAdapter
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.config import AgentConfig
from agent_core.llm import get_llm
from agent_core.cli import create_cli
from agent_core.logging import get_logger
from agent_core.validation import validate_agent_input


logger = get_logger(__name__)

DEBATE_PROMPT = """You are {name}, a {expertise}.
You are arguing {position} on this topic.
Make compelling, evidence-based arguments. Be direct and persuasive.
Keep response under 150 words. Round {round_num}."""

JUDGE_PROMPT = """You are an impartial debate judge. Evaluate both sides fairly.
Return a structured verdict with: winner, score (out of 10 each), strongest argument per side, key insights, and balanced synthesis conclusion."""


class DebateAgent:
    """Individual debate participant."""

    def __init__(self, name: str, position: str, expertise: str):
        self.name = name
        self.position = position
        self.expertise = expertise
        self.arguments: List[str] = []

    def make_argument(self, topic: str, round_num: int, opponent_last_arg: str = "") -> str:
        system_msg = DEBATE_PROMPT.format(
            name=self.name,
            expertise=self.expertise,
            position=self.position,
            round_num=round_num
        )

        if opponent_last_arg:
            user_msg = f"Topic: {topic}\n\nYour opponent just said: '{opponent_last_arg}'\n\nRespond and advance your argument:"
        else:
            user_msg = f"Topic: {topic}\n\nMake your opening argument for {self.position.upper()}:"

        llm = get_llm(config=None, temperature=0.6)  # Will be set by parent agent
        response = llm.invoke([
            SystemMessage(content=system_msg),
            HumanMessage(content=user_msg),
        ])
        argument = response.content
        self.arguments.append(argument)
        return argument


class DebateJudge:
    """Debate evaluator."""

    def __init__(self, config: AgentConfig):
        self.config = config

    def evaluate(self, topic: str, pro_agent: DebateAgent, con_agent: DebateAgent) -> dict:
        pro_args = "\n\n".join(f"Round {i+1}: {a}" for i, a in enumerate(pro_agent.arguments))
        con_args = "\n\n".join(f"Round {i+1}: {a}" for i, a in enumerate(con_agent.arguments))

        llm = get_llm(self.config, temperature=0)

        response = llm.invoke([
            SystemMessage(content=JUDGE_PROMPT),
            HumanMessage(content=f"""Topic: "{topic}"

PRO arguments ({pro_agent.name}):
{pro_args}

CON arguments ({con_agent.name}):
{con_args}

Provide your verdict:"""),
        ])
        return {"verdict": response.content}


class MultiAgentDebateAgent(LangChainAdapter):
    """Multi-Agent Debate System using LangChain orchestration."""

    name = "Multi-Agent Debate System"
    description = "Two AI agents debate a topic from opposing sides, moderated by a judge who declares a winner"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)
        self._pro_agent: DebateAgent | None = None
        self._con_agent: DebateAgent | None = None
        self._judge: DebateJudge | None = None

    def build_runnable(self) -> Runnable:
        def run_debate(inputs: dict[str, Any]) -> dict[str, Any]:
            topic = inputs["topic"]
            rounds = inputs.get("rounds", 2)

            # Initialize agents
            self._pro_agent = DebateAgent(
                name="Dr. Alex Chen",
                position="FOR",
                expertise="technology economist and AI researcher"
            )
            self._con_agent = DebateAgent(
                name="Prof. Sarah Martinez",
                position="AGAINST",
                expertise="labor economist and social policy expert"
            )
            self._judge = DebateJudge(self.config)

            logger.info(f"Starting debate: {topic} ({rounds} rounds)")

            last_con_arg = ""
            last_pro_arg = ""

            for round_num in range(1, rounds + 1):
                logger.info(f"Round {round_num}")

                # Pro argument
                pro_arg = self._pro_agent.make_argument(topic, round_num, last_con_arg)
                logger.debug(f"Pro ({self._pro_agent.name}): {pro_arg[:100]}...")

                # Con argument
                con_arg = self._con_agent.make_argument(topic, round_num, pro_arg)
                logger.debug(f"Con ({self._con_agent.name}): {con_arg[:100]}...")

                last_pro_arg = pro_arg
                last_con_arg = con_arg

            # Judge evaluation
            verdict = self._judge.evaluate(
                topic, self._pro_agent, self._con_agent
            )

            return {
                "topic": topic,
                "rounds": rounds,
                "pro_agent": self._pro_agent.name,
                "con_agent": self._con_agent.name,
                "pro_arguments": self._pro_agent.arguments,
                "con_arguments": self._con_agent.arguments,
                "verdict": verdict["verdict"],
            }

        return RunnableLambda(run_debate)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        return {
            "topic": input.query,
            "rounds": input.context.get("rounds", 2),
        }

    def map_result_to_output(self, result: Any) -> AgentOutput:
        if isinstance(result, dict):
            # Format for display
            output_parts = [
                f"⚖️  DEBATE: {result['topic']}",
                "=" * 60,
                f"🟢 FOR: {result['pro_agent']}",
                f"🔴 AGAINST: {result['con_agent']}",
                f"🏛️  Rounds: {result['rounds']}",
                "=" * 60,
            ]

            # Add rounds
            max_rounds = max(len(result['pro_arguments']), len(result['con_arguments']))
            for round_num in range(max_rounds):
                output_parts.append(f"\n--- Round {round_num + 1} ---\n")
                if round_num < len(result['pro_arguments']):
                    output_parts.append(f"🟢 {result['pro_agent']} (FOR):")
                    output_parts.append(result['pro_arguments'][round_num])
                if round_num < len(result['con_arguments']):
                    output_parts.append(f"\n🔴 {result['con_agent']} (AGAINST):")
                    output_parts.append(result['con_arguments'][round_num])

            output_parts.append(f"\n{'='*60}")
            output_parts.append("🏛️  JUDGE'S VERDICT")
            output_parts.append("=" * 60)
            output_parts.append(result['verdict'])

            content = "\n".join(output_parts)
        else:
            content = str(result)

        return AgentOutput(
            result=content,
            success=bool(content),
            metadata={"type": "multi-agent-debate"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_multi_agent_debate_cli():
    """Create CLI with debate-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="multi-agent-debate",
        help="Multi-Agent Debate System - Two AI agents debate a topic, moderated by a judge",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = MultiAgentDebateAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        topic: str = typer.Option("AI will create more jobs than it eliminates over the next decade", "--topic", help="Debate topic"),
        rounds: int = typer.Option(2, "--rounds", "-r", help="Number of debate rounds (1-4)"),
        model: str = typer.Option(config.default_model, "--model", "-m", help="LLM model"),
        temperature: float = typer.Option(config.temperature, "--temperature", "-t", help="Temperature"),
        provider: str = typer.Option(config.provider.value, "--provider", "-p", help="LLM provider"),
        verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
        json_output: bool = typer.Option(False, "--json", "-j", help="JSON output"),
    ):
        from agent_core.config import get_config, LLMProvider

        cfg = get_config()
        cfg.default_model = model
        cfg.temperature = temperature
        try:
            cfg.provider = LLMProvider(provider.lower())
        except ValueError:
            console.print(f"[red]Invalid provider: {provider}[/red]")
            raise typer.Exit(1)

        if verbose:
            cfg.log_level = "DEBUG"

        from agent_core.logging import setup_logging
        setup_logging(cfg.log_level)

        # Create fresh agent with updated config
        agent = MultiAgentDebateAgent(config=cfg)

        # Validate rounds
        rounds = max(1, min(4, rounds))

        input = AgentInput(
            query=topic,
            context={"rounds": rounds},
        )

        console.print(f"[bold cyan]Starting debate: {topic}[/bold cyan]")
        console.print(f"[dim]Rounds: {rounds}[/dim]\n")

        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]DEBATE COMPLETE[/bold green]")
                console.print("=" * 60)
                console.print(output.result)
            else:
                console.print(f"[red]Error:[/red] {output.error}")
                raise typer.Exit(1)

    @app.command("info")
    def info():
        """Show agent information."""
        from rich.table import Table
        table = Table(title=f"{agent.name} v{agent.version}")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="white")
        table.add_row("Name", agent.name)
        table.add_row("Description", agent.description)
        table.add_row("Version", agent.version)
        table.add_row("Framework", agent.framework)
        table.add_row("Default Model", config.default_model)
        console.print(table)

    return app


app = create_multi_agent_debate_cli()


if __name__ == "__main__":
    app()