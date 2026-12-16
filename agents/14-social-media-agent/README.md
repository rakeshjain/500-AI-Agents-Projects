# Social Media Content Agent

A CrewAI multi-agent crew that generates platform-optimized social media content for Twitter/X, LinkedIn, Instagram, Facebook, and Threads from a topic or article.

**Framework**: CrewAI  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. **Social Media Strategist** - Analyzes the topic, defines core message, target audience, emotional hook, and hashtags
2. **Social Media Copywriter** - Creates platform-native content for each requested platform:
   - **Twitter/X**: 2 tweet variations + thread opener (280 chars)
   - **LinkedIn**: Professional post (150-200 words) with storytelling hook
   - **Instagram**: Caption (100-150 words) + 15 hashtags
   - **Facebook**: Engaging post (100-200 words) with call-to-action
   - **Threads**: Conversational post + thread structure

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Generate content for default platforms
python agent.py --topic "The rise of AI agents in 2025"

# Custom brand and platforms
python agent.py --topic "New product launch: CloudSync Pro v3" --brand "CloudSync" --platforms "twitter,linkedin"

# Use different LLM provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --topic "AI trends"

# JSON output
python agent.py --topic "AI in healthcare" --json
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
| `AGENT_TEMPERATURE` | No | `0.7` | Sampling temperature (higher for creativity) |
| `AGENT_LOG_LEVEL` | No | `INFO` | Log level |

---

## CLI Reference

```bash
python agent.py --help
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--topic` | | Content topic (default: AI transforming software development) |
| `--brand` | | Brand name (optional) |
| `--platforms` | | Comma-separated platforms (default: twitter,linkedin,instagram) |
| `--model` | `-m` | LLM model to use |
| `--temperature` | `-t` | Sampling temperature (0.0-2.0) |
| `--provider` | `-p` | LLM provider |
| `--verbose` | `-v` | Enable verbose output |
| `--json` | `-j` | Output result as JSON |

### Commands

| Command | Description |
|---------|-------------|
| `info` | Show agent information |
| `platforms` | List supported platforms and formats |

### Examples

```bash
# Default content
python agent.py --topic "The rise of AI agents in 2025"

# With brand and custom platforms
python agent.py --topic "New product launch" --brand "CloudSync" --platforms "twitter,linkedin"

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --topic "AI trends"

# List platforms
python agent.py platforms
```

---

## Sample Output

```
$ python agent.py --topic "AI agents in 2025" --brand "TechCorp"

📱 Generating content for: twitter, linkedin, instagram
📌 Topic: AI agents in 2025

============================================================
SOCIAL MEDIA CONTENT
============================================================

## Content Strategy
**Core Message:** AI agents are revolutionizing how we work in 2025
**Target Audience:** Tech professionals, developers, business leaders
**Emotional Hook:** The future of work is already here
**Hashtags:** #AIAgents #FutureOfWork #Tech2025 #Automation #Innovation

## Twitter/X
**Tweet 1:** 🤖 2025 is the year AI agents go mainstream. From coding assistants to research analysts, autonomous AI is handling complex workflows end-to-end. The question isn't if — it's how fast you'll adopt. 🚀 #AIAgents #FutureOfWork

**Tweet 2:** Just watched an AI agent plan a trip, book flights, and sync to calendar — all from a single prompt. This isn't sci-fi anymore. It's Tuesday. 😱 #AI #Automation

**Thread Opener:** 1/5 The AI agent landscape in 2025 is exploding. Here's what you need to know... 🧵

## LinkedIn
The conversation around AI agents has shifted from "what if" to "when and how." In 2025, we're seeing the first wave of truly autonomous AI agents that can plan, execute, and iterate on complex tasks without human intervention...

At TechCorp, we've been tracking this evolution closely. The implications for knowledge work are profound: research that took days now takes minutes, code reviews happen in seconds, and routine decisions are automated.

The organizations that thrive won't be the ones with the most AI — they'll be the ones who best integrate AI agents into their human workflows. The future belongs to human-AI teams.

#AIAgents #FutureOfWork #TechLeadership #Innovation #Automation

## Instagram
🤖 2025: The Year of AI Agents 🚀

From coding to research to trip planning — autonomous AI agents are handling complex workflows end-to-end. The future of work isn't coming. It's already here.

Swipe for the platforms leading the charge →

#AIAgents #FutureOfWork #Tech2025 #ArtificialIntelligence #Automation #Innovation #TechTrends #SoftwareEngineering #DigitalTransformation #AIRevolution #MachineLearning #DeepLearning #LLMs #GenerativeAI #TechNews
```

---

## Architecture

```
Input (topic, brand, platforms)
    → [Strategist Agent] → Content Strategy (message, audience, hook, hashtags)
    → [Writer Agent] → Platform-Native Posts
    → Combined Output
```

### Crew Structure

| Agent | Role | Goal |
|-------|------|------|
| Strategist | Social Media Strategist | Define message, audience, hook, hashtags |
| Writer | Social Media Copywriter | Create platform-optimized posts |

### Process

Sequential: Strategist → Writer (context passed via CrewAI task context)

---

## Supported Platforms

| Platform | Format |
|----------|--------|
| Twitter/X | 2 tweet variations + thread opener (280 chars) |
| LinkedIn | Professional post (150-200 words) with storytelling |
| Instagram | Caption (100-150 words) + 15 hashtags |
| Facebook | Engaging post (100-200 words) + CTA |
| Threads | Conversational post + thread structure |

---

## Extending

### Add TikTok/YouTube Shorts

```python
# Add to SUPPORTED_PLATFORMS
SUPPORTED_PLATFORMS.append("tiktok")

# Add format in writing_task description
# - TikTok: Hook (3s), value (15s), CTA (2s) + trending audio
```

### Add Scheduling Integration

```python
def schedule_posts(content, platform, schedule_time):
    if platform == "twitter":
        return post_to_twitter_api(content, schedule_time)
    elif platform == "linkedin":
        return post_to_linkedin_api(content, schedule_time)
```

### Custom Brand Voice

```python
BRAND_VOICES = {
    "professional": "Authoritative, trustworthy, data-driven",
    "friendly": "Conversational, approachable, empathetic",
    "bold": "Confident, provocative, visionary",
    "playful": "Fun, creative, meme-aware",
}
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --topic "test" --json
python agent.py platforms
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Topic length limited (default 100k chars)
- **Platform validation**: Only supported platforms accepted
- **No external API calls**: Only LLM API calls (no real social media posting)