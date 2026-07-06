# Sentiment Sentinel: Autonomous Multi-Agent news Intelligence & ML Day Trading Pipeline

Sentiment Sentinel is an autonomous, multi-agent financial news intelligence and machine learning pipeline. It crawls financial news feeds, extracts structured sentiment and credibility signals via the Google Gemini 2.5 Flash API, enriches them with real-time technical indicators, and runs a Gradient Boosting regressor to predict absolute 1-hour intraday momentum returns.

It automatically filters out low-probability or underperforming setups, providing day traders with a clean, actionable pre-market dashboard showing **Entry Price, Target Profit, Stop-Loss**, and grouped news catalysts.

---

## 🚀 Key Features

* **Anti-Scraping Bypass:** Scraper Agent uses Chrome browser fingerprint impersonation (`curl_cffi`) to bypass Cloudflare security blocks (`403 Forbidden`) on premium financial news feeds.
* **Structured News Extraction:** Utilizes Google Gemini via the Google Agent Development Kit (ADK) to map unstructured articles into a structured schema containing sentiment score, credibility rating, surprise level, and impact metrics.
* **1-Hour Intraday Momentum Target:** Optimizes model training on short-term 1-hour post-open returns (`pct_change_1h`), capturing high-velocity momentum with a **17% positive correlation** to news catalysts.
* **Overfitting Safeguards:** Implements temporal cross-validation splits (`TimeSeriesSplit`) and an **Out-of-Sample MSE selector** to prevent models from flatlining.
* **Real-time Price & Database Sync:** Fallback dynamic pricing fetches missing ticker prices from `yfinance` and synchronizes them to the outcomes table.
* **Actionable Long Filter:** Filters out negative/neutral predictions by default to preserve trading capital, showing only profitable long opportunities.

---

## 📂 Project Structure

```
sentiment-sentinel/
├── app/                  # Core agent code (ADK-based)
│   ├── agent.py               # Sentiment Sentinel agent logic
│   ├── mcp_server/            # Model Context Protocol (MCP) Server
│   │   └── server.py              # Scraper Agent MCP Tool
│   └── app_utils/             # App utilities and helpers
├── pipeline.py           # Ingestion, enrichment & database outcome updating
├── train_model.py        # GridSearchCV + TimeSeriesSplit ML training script
├── predict_pre_market.py # Day trading predictions & report board generator
├── sentiment.db          # SQLite Database storing reports & outcomes
├── Dockerfile            # Container package file
├── pyproject.toml        # Project dependencies (managed by uv)
└── README.md             # This documentation
```

---

## ⚙️ Requirements

Ensure you have installed:
1. **uv** (Python package manager): [Install](https://docs.astral.sh/uv/getting-started/installation/)
2. **agents-cli** (Google Agents CLI): Install with `uv tool install google-agents-cli`
3. **Google Cloud SDK** (For deploying GCP services): [Install](https://cloud.google.com/sdk/docs/install)
4. A valid **Google Gemini API Key** configured in `.env`.

---

## 🛠️ Quick Start

### 1. Set up Environment
Create a `.env` file in the root directory:
```bash
GEMINI_API_KEY=your_gemini_api_key_here
```

### 2. Install Dependencies
```bash
agents-cli install
```

### 3. Run the Integrated Pipeline
Scout, scrape, and update database outcomes using the automated pipeline:
```bash
uv run python pipeline.py
```

### 4. Retrain the Machine Learning Model
Train the Gradient Boosting regressor on the updated 1-hour returns:
```bash
uv run python train_model.py
```

### 5. Generate Pre-Market Predictions
Generate the actionable day trading dashboard:
```bash
uv run python predict_pre_market.py --full-headlines
```

---

## 📊 Pre-Market Report Example

When the predictor agent executes, it prints a clean dashboard of actionable setups, filtering out underperforming tickers to preserve capital:

```
==============================================================================================================
                                        PRE-MARKET ML PREDICTOR REPORT
==============================================================================================================
Rank | Ticker   | Predict % | Sentiment | RSI   | Health | Entry    | Target   | Stop Loss | Headline
--------------------------------------------------------------------------------------------------------------
#1   | LCID     | +0.10%    | -0.56     | 35.3  | 37     | $6.08    | $6.09    | $5.34     | LCID Stock Rises Overnight: L...
#2   | HAS      | +0.09%    | -0.78     | 31.4  | 59     | $79.33   | $79.40   | $76.08    | Hasbro (HAS): Buy, Sell, or H...
#3   | NVDA     | +0.09%    | +0.56     | 49.3  | 100    | $194.51  | $194.68  | $184.49   | Nvidia’s Bargain Pr... (+1 more)
#4   | AVGO     | +0.08%    | +0.71     | 74.2  | 95     | $379.62  | $379.93  | $352.30   | Broadcom, Apple Exp... (+2 more)
#5   | AAPL     | +0.08%    | +0.56     | 73.1  | 85     | $309.44  | $309.70  | $296.96   | Apple and Broadcom extend cus...
==============================================================================================================
```

*Note: You can display all predictions (including negative/neutral outcomes) using the `--show-all` flag.*

---

## 📡 Model Context Protocol (MCP) Server

The web crawler is implemented as an MCP-compliant server:
* Defined in `app/mcp_server/server.py`.
* Exposes the `scrape_url` tool to scrape web contents securely using Chrome TLS signatures.
* Can be run standalone or integrated with any MCP host.
