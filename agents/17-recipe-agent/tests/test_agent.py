"""
Unit tests for Recipe Recommendation Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestRecipeAgent:
    """Tests for RecipeAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.recipe_agent import RecipeAgent, parse_json_response

        agent = RecipeAgent()
        mock_llm = MockLLM(responses=[
            json.dumps({
                "recipes": [
                    {
                        "name": "Lemon Garlic Chicken",
                        "cuisine": "Mediterranean",
                        "difficulty": "Easy",
                        "prep_time": "15 minutes",
                        "cook_time": "35 minutes",
                        "servings": 2,
                        "ingredients_needed": [
                            "Chicken thighs (2, bone-in)",
                            "Garlic (4 cloves, minced)",
                            "Lemon (1, juiced + zested)",
                            "Olive oil (3 tbsp)",
                            "Rosemary (2 sprigs, chopped)",
                            "Potatoes (500g, quartered)"
                        ],
                        "missing_ingredients": ["White wine (1/2 cup)"],
                        "instructions": [
                            "Preheat oven to 400°F",
                            "Mix marinade",
                            "Toss chicken and potatoes",
                            "Roast 35-40 minutes"
                        ],
                        "nutrition_per_serving": {"calories": 450, "protein": "35g", "carbs": "25g", "fat": "22g"},
                        "tips": "Pat chicken dry before marinating"
                    }
                ],
                "recommended": "Lemon Garlic Chicken"
            })
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid ingredients."""
        input = AgentInput(query="chicken, garlic, lemon")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty ingredients."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_parse_json_response_clean(self):
        """Test parsing clean JSON response."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.recipe_agent import parse_json_response

        text = '{"name": "Test Recipe", "cuisine": "Italian"}'
        result = parse_json_response(text)
        assert result["name"] == "Test Recipe"
        assert result["cuisine"] == "Italian"

    def test_parse_json_response_markdown(self):
        """Test parsing JSON wrapped in markdown code block."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.recipe_agent import parse_json_response

        text = '```json\n{"name": "Test Recipe"}\n```'
        result = parse_json_response(text)
        assert result["name"] == "Test Recipe"

    def test_parse_json_response_embedded(self):
        """Test parsing JSON embedded in text."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.recipe_agent import parse_json_response

        text = 'Here is the recipe: {"name": "Test"} end.'
        result = parse_json_response(text)
        assert result["name"] == "Test"

    def test_map_input_to_runnable_direct(self, agent):
        """Test mapping direct ingredients string."""
        input = AgentInput(
            query="chicken, garlic, lemon",
            context={"diet": "", "time": 30, "servings": 2}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["ingredients"] == ["chicken", "garlic", "lemon"]
        assert runnable_input["diet"] == ""
        assert runnable_input["time_limit"] == 30
        assert runnable_input["servings"] == 2

    def test_map_input_to_runnable_with_diet(self, agent):
        """Test mapping with dietary restriction."""
        input = AgentInput(
            query="tofu, broccoli",
            context={"diet": "vegan", "time": 20, "servings": 2}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["ingredients"] == ["tofu", "broccoli"]
        assert runnable_input["diet"] == "vegan"
        assert runnable_input["time_limit"] == 20

    def test_map_result_to_output(self, agent):
        """Test mapping result to AgentOutput."""
        result = {
            "recipes": [{
                "name": "Test Recipe",
                "cuisine": "Italian",
                "difficulty": "Easy",
                "prep_time": "10 min",
                "cook_time": "20 min",
                "servings": 2,
                "ingredients_needed": ["pasta", "tomato"],
                "instructions": ["Boil pasta", "Add sauce"],
                "nutrition_per_serving": {"calories": 300, "protein": "10g"},
                "tips": "Use fresh pasta"
            }],
            "recommended": "Test Recipe"
        }
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Test Recipe" in output.result
        assert "Italian" in output.result
        assert "30" in output.result or "calories" in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute(self, agent):
        """Test full agent execution."""
        input = AgentInput(
            query="pasta, tomato, basil",
            context={"diet": "", "time": 30, "servings": 2}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "pasta" in output.result.lower() or "recipe" in output.result.lower()


class TestRecipeAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.recipe_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.recipe_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Recipe generated",
            success=True,
            metadata={"type": "recipe-recommendation"},
            tokens_used=400,
            latency_ms=2000,
        )
        d = output.to_dict()

        assert d["result"] == "Recipe generated"
        assert d["success"] is True
        assert d["metadata"]["type"] == "recipe-recommendation"
        assert d["tokens_used"] == 400
        assert d["latency_ms"] == 2000


# Integration tests (require real API keys)
@pytest.mark.integration
class TestRecipeAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_recipe(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")