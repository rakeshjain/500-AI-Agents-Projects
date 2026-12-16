"""
Recipe Recommendation Agent using LangChain.

Suggests recipes based on available ingredients, dietary restrictions,
and time constraints.

Usage:
    python agent.py --ingredients "chicken, garlic, lemon, rosemary"
    python agent.py --ingredients "tofu, broccoli, soy sauce" --diet vegan --time 20
    python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --ingredients "pasta, tomato, basil"
"""

import argparse
import json
import os
import re
from typing import Any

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

RECIPE_PROMPT = """You are a professional chef and nutritionist. Given available ingredients and constraints,
suggest 3 recipes. Return JSON:
{
  "recipes": [
    {
      "name": "Recipe Name",
      "cuisine": "Italian/Asian/etc",
      "difficulty": "Easy/Medium/Hard",
      "prep_time": "X minutes",
      "cook_time": "X minutes",
      "servings": N,
      "ingredients_needed": ["ingredient (amount)"],
      "missing_ingredients": ["optional additions"],
      "instructions": ["Step 1: ...", "Step 2: ..."],
      "nutrition_per_serving": {"calories": N, "protein": "Xg", "carbs": "Xg", "fat": "Xg"},
      "tips": "Chef's tip"
    }
  ],
  "recommended": "Recipe Name (best match)"
}
Return only valid JSON."""


def parse_json_response(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


class RecipeAgent(LangChainAdapter):
    """Recipe Recommendation Agent using LangChain."""

    name = "Recipe Recommendation Agent"
    description = "Suggests recipes based on available ingredients, dietary restrictions, and time constraints"
    version = "1.0.0"
    framework = "langchain"

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config)

    def build_runnable(self) -> Runnable:
        def get_recipes(inputs: dict[str, Any]) -> dict[str, Any]:
            ingredients = inputs["ingredients"]
            diet = inputs.get("diet", "")
            time_limit = inputs.get("time_limit", 0)
            servings = inputs.get("servings", 2)

            constraints = []
            if diet:
                constraints.append(f"Dietary restriction: {diet}")
            if time_limit:
                constraints.append(f"Max total time: {time_limit} minutes")
            if servings:
                constraints.append(f"Servings needed: {servings}")

            llm = get_llm(self.config, temperature=0.5)

            messages = [
                SystemMessage(content=RECIPE_PROMPT),
                HumanMessage(content=f"Available ingredients: {', '.join(ingredients)}\n\nConstraints:\n{chr(10).join(constraints) if constraints else 'None'}"),
            ]

            response = llm.invoke(messages)
            return parse_json_response(response.content)

        return RunnableLambda(get_recipes)

    def map_input_to_runnable(self, input: AgentInput) -> dict[str, Any]:
        ingredients_str = input.query
        # Parse ingredients from comma-separated string
        ingredients = [i.strip() for i in ingredients_str.split(",") if i.strip()]

        return {
            "ingredients": ingredients,
            "diet": input.context.get("diet", ""),
            "time_limit": input.context.get("time", 0),
            "servings": input.context.get("servings", 2),
        }

    def map_result_to_output(self, result: Any) -> AgentOutput:
        if isinstance(result, dict):
            recipes = result.get("recipes", [])
            recommended = result.get("recommended", "N/A")

            # Format output for display
            output_parts = [f"✅ RECOMMENDED: {recommended}"]
            output_parts.append("=" * 60)

            for recipe in recipes:
                output_parts.append(f"\n🍽️  {recipe.get('name', 'Recipe')} ({recipe.get('cuisine', 'N/A')})")
                output_parts.append(f"⏱️  Prep: {recipe.get('prep_time', 'N/A')} | Cook: {recipe.get('cook_time', 'N/A')} | Difficulty: {recipe.get('difficulty', 'N/A')}")
                output_parts.append(f"👥 Serves: {recipe.get('servings', 'N/A')}")

                output_parts.append("\n📝 Ingredients:")
                for ing in recipe.get("ingredients_needed", []):
                    output_parts.append(f"  • {ing}")

                if recipe.get("missing_ingredients"):
                    output_parts.append(f"\n➕ Optional additions: {', '.join(recipe['missing_ingredients'])}")

                output_parts.append("\n👨‍🍳 Instructions:")
                for i, step in enumerate(recipe.get("instructions", []), 1):
                    output_parts.append(f"  {i}. {step}")

                n = recipe.get("nutrition_per_serving", {})
                if n:
                    output_parts.append(f"\n🥗 Nutrition: {n.get('calories', '?')} cal | Protein: {n.get('protein', '?')} | Carbs: {n.get('carbs', '?')} | Fat: {n.get('fat', '?')}")

                if recipe.get("tips"):
                    output_parts.append(f"\n💡 Chef's tip: {recipe['tips']}")

                output_parts.append("\n" + "-" * 40)

            content = "\n".join(output_parts)
        else:
            content = str(result)

        return AgentOutput(
            result=content,
            success=bool(content),
            metadata={"type": "recipe-recommendation"},
        )

    def validate_input(self, input: AgentInput) -> bool:
        result = validate_agent_input(input)
        return result.is_valid


def create_recipe_cli():
    """Create CLI with recipe-specific options."""
    import typer
    from rich.console import Console

    console = Console()

    app = typer.Typer(
        name="recipe-agent",
        help="Recipe Recommendation Agent - Suggests recipes based on ingredients, diet, and time",
        add_completion=False,
        rich_markup_mode="rich",
    )

    config = AgentConfig()
    agent = RecipeAgent(config)

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        ingredients: str = typer.Option("chicken breast, garlic, lemon, olive oil, rosemary, potatoes", "--ingredients", "-i", help="Comma-separated ingredients"),
        diet: str = typer.Option("", "--diet", "-d", help="Dietary restriction (vegan, vegetarian, gluten-free, keto, etc.)"),
        time: int = typer.Option(0, "--time", "-t", help="Max cooking time in minutes"),
        servings: int = typer.Option(2, "--servings", "-s", help="Number of servings"),
        model: str = typer.Option(config.default_model, "--model", "-m", help="LLM model"),
        temperature: float = typer.Option(config.temperature, "--temperature", help="Temperature"),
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
        agent = RecipeAgent(config=cfg)

        input = AgentInput(
            query=ingredients,
            context={"diet": diet, "time": time, "servings": servings},
        )

        console.print(f"[bold cyan]Finding recipes with: {ingredients}[/bold cyan]")
        if diet:
            console.print(f"[dim]Diet: {diet}[/dim]")
        if time:
            console.print(f"[dim]Max time: {time} minutes[/dim]")

        output = agent.execute(input)

        if json_output:
            import json
            console.print(json.dumps(output.to_dict(), indent=2))
        else:
            if output.success:
                console.print(f"\n[bold green]RECIPE RECOMMENDATIONS[/bold green]")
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


app = create_recipe_cli()


if __name__ == "__main__":
    app()