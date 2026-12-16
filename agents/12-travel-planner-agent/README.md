# Travel Planner Agent

A CrewAI multi-agent crew that creates personalized travel itineraries with destination research, day-by-day activities, and budget analysis.

**Framework**: CrewAI  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. **Destination Researcher** - Gathers key travel insights about the destination
2. **Activity Planner** - Creates detailed day-by-day itinerary with morning/afternoon/evening activities
3. **Budget Analyst** - Provides itemized cost breakdown and money-saving tips

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Plan a trip
python agent.py --destination "Tokyo, Japan" --days 5 --budget 2000

# Custom interests
python agent.py --destination "Paris, France" --days 7 --budget 5000 --interests "art, food, history"

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --destination "Bali, Indonesia"

# JSON output
python agent.py --destination "London, UK" --json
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
| `AGENT_TEMPERATURE` | No | `0.4` | Sampling temperature |
| `AGENT_LOG_LEVEL` | No | `INFO` | Log level |

---

## CLI Reference

```bash
python agent.py --help
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--destination` | `-d` | Travel destination (default: Tokyo, Japan) |
| `--days` | | Number of days (default: 7) |
| `--budget` | `-b` | Total budget in USD (default: 3000) |
| `--interests` | `-i` | Traveler interests (default: food, culture, history) |
| `--model` | `-m` | LLM model to use |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |

### Examples

```bash
# Basic trip
python agent.py --destination "Tokyo, Japan" --days 5 --budget 2000

# Custom trip
python agent.py --destination "Paris, France" --days 7 --budget 5000 --interests "art, food, history"

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --destination "Bali, Indonesia"
```

---

## Sample Output

```
✈️  Planning 5-day trip to Tokyo, Japan (Budget: $2000)

============================================================
TRAVEL ITINERARY
============================================================
## Destination Research: Tokyo, Japan

**Best Time to Visit:** March-May (cherry blossoms) or Oct-Nov (autumn foliage)
**Neighborhoods:** Shinjuku (nightlife), Shibuya (shopping), Asakusa (traditional)
**Must-See:** Senso-ji Temple, Tsukiji Fish Market, Meiji Shrine, TeamLab Borderless

## 5-Day Itinerary

### Day 1: Arrival & Shinjuku
- **Morning:** Arrive, check into hotel in Shinjuku
- **Afternoon:** Explore Omoide Yokocho, Tokyo Metropolitan Government Observatory
- **Evening:** Dinner at Omoide Yokocho (yakitori), Golden Gai bars

### Day 2: Traditional Tokyo
- **Morning:** Senso-ji Temple, Asakusa shopping street
- **Afternoon:** Ueno Park, Ameya-Yokocho Market
- **Evening:** Izakaya in Ueno

### Day 3: Modern Tokyo
- **Morning:** TeamLab Borderless, Odaiba
- **Afternoon:** Shibuya Crossing, Hachiko Statue
- **Evening:** Roppongi Hills, Mori Art Museum

## Budget Breakdown (5 days, $2000)

| Category | Estimated Cost | Daily Avg |
|----------|----------------|-----------|
| Flights | $800 | - |
| Accommodation (4 nights) | $600 | $150 |
| Food | $300 | $60 |
| Activities | $150 | $30 |
| Transport | $100 | $20 |
| **Total** | **$1,950** | **$390/day** |

**Money-Saving Tips:** Use Suica card for transit, eat at convenience stores for breakfast, visit free attractions
```

---

## Architecture

```
Input (destination, days, budget, interests)
    → [Researcher Agent] → Destination Brief
    → [Planner Agent] → Day-by-Day Itinerary
    → [Budget Analyst] → Cost Breakdown
    → Combined Output
```

### Crew Structure

| Agent | Role | Goal |
|-------|------|------|
| Researcher | Destination Researcher | Gather destination insights and practical tips |
| Planner | Travel Itinerary Planner | Create detailed day-by-day itinerary |
| Budget Analyst | Travel Budget Analyst | Estimate costs and provide money-saving tips |

### Process

Sequential: Researcher → Planner → Budget Analyst (context passed via CrewAI task context)

---

## Extending

### Add Accommodation Finder Agent

```python
accommodation_agent = create_agent(
    role="Accommodation Finder",
    goal="Find best hotels/airbnbs within budget and location preferences",
    backstory="Hotel concierge with insider knowledge of best stays",
    llm=llm,
)
```

### Add Local Guide Agent

```python
local_guide = create_agent(
    role="Local Guide",
    goal="Provide insider tips, hidden gems, and cultural etiquette",
    backstory="Local resident who knows the city like the back of their hand",
    llm=llm,
)
```

### Add Export Formats

```python
def export_itinerary(itinerary, format="pdf"):
    if format == "pdf":
        return export_to_pdf(itinerary)
    elif format == "ical":
        return export_to_ical(itinerary)
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --destination "Test" --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Destination length limited (default 100k chars)
- **Budget validation**: Ensures budget is positive number
- **No external API calls**: Only LLM API calls (no real booking APIs)