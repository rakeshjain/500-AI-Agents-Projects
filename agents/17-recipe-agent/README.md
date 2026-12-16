# Recipe Recommendation Agent

A LangChain agent that suggests recipes based on available ingredients, dietary restrictions, and time constraints.

**Framework**: LangChain  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐ Beginner

---

## What it does

1. Takes available ingredients (comma-separated)
2. Applies dietary restrictions (vegan, vegetarian, gluten-free, keto, etc.)
3. Respects time constraints
4. Suggests 3 recipes with:
   - Cuisine type
   - Difficulty level
   - Prep & cook times
   - Servings
   - Complete ingredient list with amounts
   - Missing/optional ingredients
   - Step-by-step instructions
   - Nutrition info per serving
   - Chef's tips

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Find recipes with ingredients
python agent.py --ingredients "chicken, garlic, lemon, olive oil, rosemary, potatoes"

# With dietary restriction
python agent.py --ingredients "tofu, broccoli, soy sauce" --diet vegan --time 20

# Custom servings
python agent.py --ingredients "pasta, tomato, basil" --servings 4

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --ingredients "beef, onion, tomato"

# JSON output
python agent.py --ingredients "eggs, cheese, spinach" --json
```

---

## Configuration

| Env Var | Required | Default | Description |
|---------|----------|---------|-------------|
| `AGENT_PROVIDER` | No | `openai` | LLM provider: `openai`, `anthropic`, `google`, `ollama` |
| `AGENT_OPENAI_API_KEY` | If OpenAI | - | OpenAI API key |
| `AGENT_ANTHROPIC_API_KEY` | If Anthropic | - | Anthropic API key |
| `AGENT_GOOGLE_API_KEY` | If Google | - | Google API key |
| `AGENT_OLLAMA_BASE_URL` | If Ollama | `http://localhost:11434` | Ollama server URL |
| `AGENT_DEFAULT_MODEL` | No | `gpt-4o-mini` | Default model name |
| `AGENT_TEMPERATURE` | No | `0.5` | Sampling temperature (higher for creativity) |
| `AGENT_LOG_LEVEL` | No | `INFO` | Log level |

---

## CLI Reference

```bash
python agent.py --help
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--ingredients` | `-i` | Comma-separated ingredients (default: chicken, garlic, lemon, olive oil, rosemary, potatoes) |
| `--diet` | `-d` | Dietary restriction (vegan, vegetarian, gluten-free, keto, etc.) |
| `--time` | `-t` | Max cooking time in minutes |
| `--servings` | `-s` | Number of servings (default: 2) |
| `--model` | `-m` | LLM model to use |
| `--temperature` | | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |

### Examples

```bash
# Basic recipe
python agent.py --ingredients "chicken, garlic, lemon, olive oil, rosemary, potatoes"

# Vegan, quick meal
python agent.py --ingredients "tofu, broccoli, soy sauce, ginger" --diet vegan --time 20

# Family dinner
python agent.py --ingredients "ground beef, pasta, tomato, onion" --servings 4

# Keto diet
python agent.py --ingredients "salmon, asparagus, butter, lemon" --diet keto

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --ingredients "shrimp, garlic, butter"
```

---

## Sample Output

```
✅ RECOMMENDED: Lemon Garlic Chicken with Roasted Potatoes
============================================================

🍽️  Lemon Garlic Chicken with Roasted Potatoes (Mediterranean)
⏱️  Prep: 15 minutes | Cook: 35 minutes | Difficulty: Easy
👥 Serves: 2

📝 Ingredients:
  • Chicken thighs (2, bone-in)
  • Garlic (4 cloves, minced)
  • Lemon (1, juiced + zested)
  • Olive oil (3 tbsp)
  • Rosemary (2 sprigs, chopped)
  • Potatoes (500g, quartered)
  • Salt & pepper (to taste)

➕ Optional additions: White wine (1/2 cup), Cherry tomatoes (1 cup)

👨‍🍳 Instructions:
  1. Preheat oven to 400°F (200°C)
  2. Mix garlic, lemon juice, lemon zest, olive oil, rosemary, salt, pepper
  2. Toss chicken and potatoes in marinade, let sit 10 minutes
  3. Arrange on baking sheet, skin side up
  4. Roast 35-40 minutes until chicken reaches 165°F
  5. Broil 2 minutes for crispy skin
  6. Rest 5 minutes before serving

🥗 Nutrition: 450 cal | Protein: 35g | Carbs: 25g | Fat: 22g

💡 Chef's tip: Pat chicken dry before marinating for crispier skin!

----------------------------------------
```

---

## Architecture

```
Ingredients + Constraints → [LangChain Runnable] → LLM → Structured JSON → Formatted Output
```

### Components

| Component | Description |
|-----------|-------------|
| `RECIPE_PROMPT` | System prompt for professional chef + nutritionist persona |
| `parse_json_response()` | Robust JSON extraction from LLM response |
| `RunnableLambda` | Wraps recipe generation in LangChain Runnable |

---

## Extending

### Add Meal Planning

```python
def generate_meal_plan(ingredients, days=7):
    """Generate weekly meal plan from ingredients."""
    # Group recipes by type (breakfast, lunch, dinner)
    # Balance nutrition across days
    # Generate shopping list
    ...
```

### Add Nutritional Filtering

```python
def filter_by_nutrition(recipes, max_calories=500, min_protein=20):
    """Filter recipes by nutritional criteria."""
    return [r for r in recipes if r['nutrition']['calories'] <= max_calories 
            and r['nutrition']['protein'] >= min_protein]
```

### Add Cuisine Preferences

```python
CUISINE_PREFERENCES = {
    "italian": ["pasta", "tomato", "basil", "olive oil"],
    "mexican": ["tortilla", "beans", "chili", "avocado"],
    "asian": ["soy sauce", "ginger", "garlic", "rice"],
}
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --ingredients "chicken, garlic" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Ingredients length limited (default 100k chars)
- **Diet validation**: Only known dietary restrictions accepted
- **No external API calls**: Only LLM API calls (no real recipe APIs)