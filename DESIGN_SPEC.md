# Design Specification: Sentiment Sentinel

## Overview
**Sentiment Sentinel** is a modular finance-news analysis agent built on the Google Agent Development Kit (ADK) and Gemini Pro. Its goal is to analyze financial news articles via a provided URL and classify the content as genuine, biased, or part of a pump-and-dump manipulation scheme. 

To achieve this cleanly, the system is split into:
1. A standalone **FastMCP Web Scraper server** that extracts clean text from a URL, caps it at 15,000 characters, and serves it over the Model Context Protocol (MCP).
2. A **Two-Agent ADK Sequential Pipeline** consisting of a tool-using scraper agent and a structured analyzer agent that outputs a strict JSON schema.

## Architecture

### 1. Two-Stage Execution Flow
Because Gemini's structured output mode (`output_schema`) disables tool execution, we decouple tool-calling (web scraping) from structured analysis using a sequential two-agent chain:

```mermaid
sequenceDiagram
    autonumber
    User->>SequentialAgent: Input: URL
    SequentialAgent->>ScraperAgent: Forward Input
    ScraperAgent->>FastMCP Scraper: Call Tool (scrape_url)
    FastMCP Scraper-->>ScraperAgent: Return clean text (cap 15k chars)
    ScraperAgent->>State: Store in session state (scraped_content)
    SequentialAgent->>AnalyzerAgent: Run Analyzer
    State->>AnalyzerAgent: Fetch scraped_content from state
    AnalyzerAgent->>AnalyzerAgent: Evaluate sentiment & risk
    AnalyzerAgent-->>User: Structured JSON Output
```

### 2. FastMCP Web Scraper Server
- Built using Python's `mcp` SDK (`FastMCP`).
- Uses `httpx` to download HTML from financial news links with a realistic User-Agent.
- Uses `BeautifulSoup` to parse HTML, discarding non-content tags (e.g. scripts, styles, headers, footers, navs, asides).
- Retains only raw, cleaned body text.
- Truncates the resulting text to exactly 15,000 characters maximum before returning.
- Designed as a decoupled, modular microservice running on the stdio transport, making it ready for Cloud Run deployment.

### 3. Sentiment Sentinel Agents

#### ScraperAgent
- **Model**: `gemini-2.5-pro`
- **Tools**: Connected to the `scrape_url` tool exposed by the FastMCP server.
- **Instruction**: Extract the URL from the user input, run `scrape_url`, and output the returned text.
- **Output Key**: `scraped_content` (saved to session state).

#### AnalyzerAgent
- **Model**: `gemini-2.5-pro`
- **Instruction**: Read `{scraped_content}` from the state, analyze the content for genuine sentiment, bias, or pump-and-dump signals, and return the structured evaluation.
- **Output Schema**: Strict JSON output using Pydantic:
  - `sentiment_score`: Integer from 1 to 10.
  - `manipulation_risk`: Boolean indicating pump-and-dump or malicious intent.
  - `reasoning_summary`: Short explanation of the score and risk.

## Directory Structure
```
sentiment-sentinel/
├── app/
│   ├── __init__.py         # App registration
│   ├── agent.py            # Agent pipeline and agents definitions
│   ├── tools.py            # MCP tool integration
│   ├── fast_api_app.py     # Local uvicorn execution
│   └── mcp_server/
│       └── server.py       # Standalone FastMCP server code
├── pyproject.toml          # Project configuration & dependencies
└── AGENTS.md               # Agent guidance and instruction
```

## Running the Agent
1. Install dependencies:
   ```bash
   agents-cli install
   ```
2. Run the playground:
   ```bash
   agents-cli playground
   ```
3. Test a URL:
   ```bash
   agents-cli run "https://example.com/financial-news-article"
   ```
