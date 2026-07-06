# ruff: noqa
import os
from dotenv import load_dotenv
load_dotenv()

import google.auth
from pydantic import BaseModel, Field
from typing import Literal

from google.adk.agents import LlmAgent
from google.adk.workflow import Workflow, START
from google.adk.apps import App

from app.tools import tools

# Initialize GCP/AI Studio environment variables safely
api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

if api_key:
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
else:
    try:
        _, project_id = google.auth.default()
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
    except Exception:
        project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "mock-project-id")
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
    os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


class CompanyImpact(BaseModel):
    company_name: str = Field(
        ...,
        description="The name of the company and ticker symbol if applicable (e.g. Apple Inc. (AAPL))."
    )
    impact_direction: Literal["positive", "negative", "neutral"] = Field(
        ...,
        description="Whether the news is positive, negative, or neutral for this company."
    )
    impact_directness: Literal["direct", "indirect"] = Field(
        ...,
        description="Whether the company is directly mentioned/impacted, or indirectly impacted (e.g. suppliers, competitors, downstream users)."
    )
    explanation: str = Field(
        ...,
        description="A short explanation of how the company is impacted."
    )


class SentimentAnalysis(BaseModel):
    thinking_process: str = Field(
        ...,
        description=(
            "Detailed step-by-step reasoning. Break down the article's claims, analyze the tone, "
            "evaluate credibility/bias, and identify which companies and industries are impacted directly or indirectly."
        )
    )
    sentiment_score: int = Field(
        ...,
        description="An integer from 1 to 10 representing the overall market/asset sentiment (1=extremely bearish, 10=extremely bullish)."
    )
    manipulation_risk: bool = Field(
        ...,
        description="True if the content shows high risk of pump-and-dump, market manipulation, or extreme artificial bias. False otherwise."
    )
    reasoning_summary: str = Field(
        ...,
        description="A short summary of the final sentiment and manipulation risk decision."
    )
    impact_magnitude: Literal["high", "medium", "low"] = Field(
        ...,
        description="The estimated magnitude of the market/price impact of this catalyst."
    )
    impact_horizon: Literal["intraday", "swing", "long-term"] = Field(
        ...,
        description="The expected timeframe of the price impact (intraday (hours), swing (1-5 days), long-term (weeks))."
    )
    credibility_score: int = Field(
        ...,
        description="A score from 1 to 100 representing source credibility, presence of hard metrics, and lack of promotional hype/bias."
    )
    surprise_score: int = Field(
        ...,
        description="A score from 1 to 5 representing how unexpected this news is to the market (1=fully anticipated/scheduled event, 5=completely unexpected shock/black swan)."
    )
    impacted_industries: list[str] = Field(
        ...,
        description="A list of industries or sectors impacted by this news (e.g., Tech, Real Estate, Automotive)."
    )
    company_impacts: list[CompanyImpact] = Field(
        ...,
        description="A list of specific companies impacted by this news, and how they are affected."
    )


# 1. ScraperAgent: Uses FastMCP tool to fetch the text and stores it in state
scraper_agent = LlmAgent(
    name="scraper_agent",
    model="gemini-2.5-flash",
    instruction=(
        "You are the web scraper stage of the Sentiment Sentinel. "
        "Your task is to take the user's input URL and run the `scrape_url` tool to extract "
        "the content. Output the exact raw text returned by the tool without summarizing or "
        "modifying it. If the input is not a valid URL or the tool fails, explain that clearly."
    ),
    tools=tools,
    output_key="scraped_content",
)


# 2. AnalyzerAgent: Reads the scraped text from state and outputs structured JSON
analyzer_agent = LlmAgent(
    name="analyzer_agent",
    model="gemini-2.5-flash",
    instruction=(
        "You are the sentiment analyzer stage of the Sentiment Sentinel. "
        "Analyze the financial news content provided in `{scraped_content}`. "
        "Perform a thorough analysis: determine the sentiment (1 to 10), detect if there is "
        "manipulation risk, and provide a reasoning summary. "
        "Output your response strictly conforming to the requested JSON schema."
    ),
    output_schema=SentimentAnalysis,
    output_key="final_analysis",
)


# 3. Root Agent: Workflow pipeline coordinating scraper and analyzer
root_agent = Workflow(
    name="sentiment_sentinel",
    edges=[
        (START, scraper_agent),
        (scraper_agent, analyzer_agent),
    ],
)


# 4. App registration
app = App(
    root_agent=root_agent,
    name="app",
)
