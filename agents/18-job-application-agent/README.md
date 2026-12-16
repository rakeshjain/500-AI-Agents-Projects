# Job Application Agent

A CrewAI multi-agent system that analyzes job descriptions and candidate profiles to generate tailored application materials including cover letters, resume bullets, interview prep questions, and salary negotiation ranges.

**Framework**: CrewAI  
**LLM**: Multi-provider (OpenAI, Anthropic, Google, Ollama)  
**Difficulty**: ⭐⭐ Intermediate

---

## What it does

1. **Job Requirements Analyst** - Analyzes the job description to extract:
   - Top 5 required skills
   - Culture signals and company values
   - Potential red flags
   - Key phrases to mirror

2. **Career Coach & Application Writer** - Creates tailored materials:
   - Cover letter (250-300 words, 3 paragraphs)
   - Top 5 resume bullets tailored to the role
   - 10 interview questions (5 behavioral + 5 technical) with answer frameworks
   - Salary negotiation range estimate

---

## Quick Start

```bash
# Install base dependencies
pip install -r ../../requirements-base.txt -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys

# Run with sample data
python agent.py

# Custom job description and candidate
python agent.py --job-desc "Senior Python Engineer at Stripe..." --candidate "7 years Python, FastAPI..."

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --job-desc "..." --candidate "..."

# JSON output
python agent.py --json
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
| `--job-desc` | `-j` | Job description text |
| `--candidate` | `-c` | Candidate profile summary |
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
# Run with sample data
python agent.py

# Custom job and candidate
python agent.py --job-desc "Senior Python Engineer at Stripe..." --candidate "7 years Python, FastAPI..."

# Different provider
python agent.py --provider anthropic --model claude-3-5-sonnet-20241022 --job-desc "..." --candidate "..."
```

---

## Sample Output

```
============================================================
JOB APPLICATION PACKAGE
============================================================

## Job Analysis
**Key Requirements:** Python (5+ years), Distributed Systems, REST APIs, PostgreSQL, Redis, Kubernetes
**Culture Signals:** High-performance, technical excellence, mentorship, cross-functional collaboration
**Keywords to Mirror:** High-performance APIs, technical leadership, mentorship, cross-functional

---

## Cover Letter
Dear Hiring Team,

When I read about Stripe's API Platform team building infrastructure that powers millions of businesses, I knew I had to apply. Having spent 7 years building and scaling Python APIs—including an API platform handling 5M requests/day at DataCorp—I understand the unique challenges of high-throughput, low-latency systems.

At DataCorp, I led a team of 4 engineers to redesign our core API platform, reducing latency by 40% while increasing throughput 3x. This involved migrating from a monolithic Django architecture to a FastAPI-based microservices platform on Kubernetes, with PostgreSQL and Redis for data layer optimization. I've also mentored 3 junior engineers, establishing code review standards and technical onboarding processes that reduced onboarding time by 50%.

Stripe's mission to increase the GDP of the internet resonates deeply with my experience building developer-facing platforms. I'm excited to bring my expertise in high-performance Python APIs, distributed systems design, and technical mentorship to the API Platform team. I'd welcome the opportunity to discuss how my background aligns with your team's goals.

Thank you for your consideration.

---

## Top 5 Resume Bullets to Highlight
1. **Built API platform handling 5M requests/day** using FastAPI, Kubernetes, PostgreSQL, Redis — reduced latency 40%
2. **Led team of 4 engineers** through monolith-to-microservices migration on AWS/Kubernetes
3. **Reduced API latency by 40%** through async optimization, Redis caching, and query optimization
4. **Mentored 3 junior engineers** — established code review standards, reduced onboarding by 50%
5. **Designed REST APIs** handling millions of requests/day with 99.99% uptime

---

## Interview Questions

### Behavioral (5)
1. **Tell me about a time you had to make a difficult technical trade-off.**  
   *Framework: Situation → Task → Action → Result (STAR). Focus on stakeholder communication.*

2. **Describe a time you mentored a junior engineer who was struggling.**  
   *Framework: Situation → Coaching approach → Outcome. Emphasize empathy + structure.*

3. **Tell me about a production incident you led the response for.**  
   *Framework: Detection → Triage → Resolution → Post-mortem. Emphasize blameless culture.*

4. **How do you handle disagreements with product managers on technical feasibility?**  
   *Framework: Listen → Data-driven analysis → Collaborative solution → Document decision.*

5. **Describe a project where you had to learn a new technology quickly.**  
   *Framework: Context → Learning approach → Application → Knowledge sharing.*

### Technical (5)
1. **Design a rate-limiting system for a high-throughput API.**  
   *Key points: Token bucket vs sliding window, Redis implementation, distributed considerations.*

2. **How would you optimize a slow PostgreSQL query in a high-traffic API?**  
   *Key points: EXPLAIN ANALYZE, indexes, connection pooling, read replicas, caching.*

3. **Explain how you'd design a distributed cache invalidation strategy.**  
   *Key points: Write-through vs write-back, TTL vs event-driven, consistency tradeoffs.*

4. **How do you ensure API backward compatibility during deployments?**  
   *Key points: Versioning strategies, contract testing, feature flags, gradual rollout.*

5. **Design a system to handle 10x traffic spike gracefully.**  
   *Key points: Auto-scaling, circuit breakers, queue-based processing, graceful degradation.*

---

## Salary Negotiation Range
**Estimated Range:** $180,000 - $240,000 base + equity  
**Rationale:** Senior Python Engineer at fintech unicorn (Stripe), 7 years experience, team lead experience, Bay Area market
```

---

## Architecture

```
Job Description + Candidate Profile
    → [Analyst Agent] → Job Analysis (skills, culture, keywords)
    → [Writer Agent] → Cover Letter + Resume Bullets + Interview Prep + Salary Range
    → Combined Output
```

### Crew Structure

| Agent | Role | Goal |
|-------|------|------|
| Analyst | Job Requirements Analyst | Extract requirements, culture signals, keywords |
| Writer | Career Coach & Application Writer | Create tailored application materials |

### Process

Sequential: Analyst → Writer (context passed via CrewAI task context)

---

## Extending

### Add Portfolio/GitHub Analysis

```python
github_analyst = create_agent(
    role="GitHub Portfolio Analyst",
    goal="Analyze candidate's GitHub for relevant projects and code quality",
    backstory="Technical recruiter who evaluates code portfolios.",
    llm=llm,
)
```

### Add Company Research Agent

```python
researcher = create_agent(
    role="Company Researcher",
    goal="Research company culture, recent news, tech stack, interview process",
    backstory="Research analyst specializing in tech company intelligence.",
    llm=llm,
)
```

### Add ATS Optimization

```python
def optimize_for_ats(text: str, keywords: list[str]) -> str:
    """Ensure key terms appear naturally for ATS parsing."""
    # Add missing keywords naturally
    ...
```

### Export Formats

```python
def export_application(package, format="pdf"):
    if format == "pdf":
        return generate_pdf(package)
    elif format == "docx":
        return generate_docx(package)
    elif format == "markdown":
        return package.to_markdown()
```

---

## Testing

```bash
# Run unit tests
pytest tests/

# Smoke test
python agent.py --help
python agent.py --json
```

---

## Security Notes

- **Fail-closed**: On error, returns redacted output
- **Secret redaction**: API keys automatically redacted from logs
- **Input validation**: Job description length limited (default 100k chars)
- **PII handling**: Candidate profile processed but not stored
- **No external API calls**: Only LLM API calls