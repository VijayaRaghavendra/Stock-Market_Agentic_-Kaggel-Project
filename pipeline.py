import os
import sys
import uuid
import hashlib
import logging
import sqlite3
import re
import asyncio
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from typing import List, Literal, Optional, Tuple
from urllib.parse import urlparse

from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Ensure local imports work correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import ADK agent components
from app.agent import app as adk_app
from google.adk.runners import InMemoryRunner
from google.genai import types
from google.genai import Client

import yfinance as yf
import pandas as pd
import numpy as np

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("StockMarketPipeline")

DB_NAME = "sentiment.db"
CACHE_DB_NAME = "cache.db"

# --- DATA MODELS (Pydantic V2) ---

class ScoutOutput(BaseModel):
    transaction_id: uuid.UUID
    ticker: str
    company_name: str
    discovered_timestamp: datetime
    article_timestamp: datetime
    source_domain: str
    url: str
    headline: str
    catalyst_type: str


class CompanyImpact(BaseModel):
    ticker: str
    company_name: str
    impact_direction: Literal["positive", "negative", "neutral"]
    impact_directness: Literal["direct", "indirect"]
    explanation: str


class SentinelOutput(BaseModel):
    sentiment_score: float  # Range -2.0 to 2.0 or -1.0 to 1.0
    manipulation_risk: bool
    reasoning_summary: str
    impact_magnitude: Literal["high", "medium", "low"]
    impact_horizon: Literal["intraday", "swing", "long-term"]
    credibility_score: int
    surprise_score: int
    impacted_industries: List[str]
    company_impacts: List[CompanyImpact]


# --- SCOUT LLM BATCH FILTER MODELS ---

class DiscoveredCatalyst(BaseModel):
    headline: str = Field(..., description="The exact headline of the news article.")
    url: str = Field(..., description="The exact URL of the news article.")
    ticker: str = Field(..., description="The stock ticker symbol of the primarily impacted company (e.g. AAPL, NVDA, LMT). Should be uppercase.")
    company_name: str = Field(..., description="The name of the company primarily impacted.")
    catalyst_type: str = Field(..., description="The type of catalyst (e.g. earnings, merger, acquisition, contract, partnership, lawsuit, restructure, dividend).")
    explanation: str = Field(..., description="Brief 1-sentence justification of why this is a high-impact catalyst for this company.")


class ScoutBatchFilter(BaseModel):
    matches: List[DiscoveredCatalyst] = Field(..., description="List of all discovered high-impact corporate catalysts. Return empty list if none match.")


# --- DATABASE OPERATIONS ---

def init_dbs():
    """Initialize the SQLite databases and create tables if they do not exist."""
    # 1. Sentiment Relational DB
    logger.info(f"Initializing Sentiment DB: {DB_NAME}")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sentiment_reports (
        transaction_id TEXT PRIMARY KEY,
        ticker TEXT,
        company_name TEXT,
        discovered_timestamp TEXT,
        article_timestamp TEXT,
        source_domain TEXT,
        url TEXT,
        headline TEXT,
        catalyst_type TEXT,
        sentiment_score REAL,
        manipulation_risk INTEGER,
        reasoning_summary TEXT,
        impact_magnitude TEXT,
        impact_horizon TEXT,
        credibility_score INTEGER,
        surprise_score INTEGER
    )
    """)
    
    # Run migration checks to add new columns if they do not exist
    cursor.execute("PRAGMA table_info(sentiment_reports)")
    columns = [col[1] for col in cursor.fetchall()]
    if "impact_magnitude" not in columns:
        cursor.execute("ALTER TABLE sentiment_reports ADD COLUMN impact_magnitude TEXT")
    if "impact_horizon" not in columns:
        cursor.execute("ALTER TABLE sentiment_reports ADD COLUMN impact_horizon TEXT")
    if "credibility_score" not in columns:
        cursor.execute("ALTER TABLE sentiment_reports ADD COLUMN credibility_score INTEGER")
    if "surprise_score" not in columns:
        cursor.execute("ALTER TABLE sentiment_reports ADD COLUMN surprise_score INTEGER")
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS company_impacts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        transaction_id TEXT,
        ticker TEXT,
        company_name TEXT,
        impact_direction TEXT,
        impact_directness TEXT,
        explanation TEXT,
        FOREIGN KEY (transaction_id) REFERENCES sentiment_reports (transaction_id)
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS trade_outcomes (
        transaction_id TEXT PRIMARY KEY,
        ticker TEXT,
        entry_timestamp TEXT,
        entry_price REAL,
        price_15m REAL,
        pct_change_15m REAL,
        price_1h REAL,
        pct_change_1h REAL,
        price_1d REAL,
        pct_change_1d REAL,
        price_5d REAL,
        pct_change_5d REAL,
        max_drawdown_1d REAL,
        last_updated TEXT,
        FOREIGN KEY (transaction_id) REFERENCES sentiment_reports (transaction_id)
    )
    """)
    
    cursor.execute("PRAGMA table_info(trade_outcomes)")
    outcomes_cols = [col[1] for col in cursor.fetchall()]
    if "max_drawdown_1d" not in outcomes_cols:
        cursor.execute("ALTER TABLE trade_outcomes ADD COLUMN max_drawdown_1d REAL")
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS technical_signals (
        transaction_id TEXT PRIMARY KEY,
        ticker TEXT,
        timestamp TEXT,
        rsi_14 REAL,
        ema_20 REAL,
        ema_50 REAL,
        ema_200 REAL,
        atr REAL,
        FOREIGN KEY (transaction_id) REFERENCES sentiment_reports (transaction_id)
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS company_fundamentals (
        ticker TEXT PRIMARY KEY,
        debt_to_equity REAL,
        gross_margin REAL,
        profit_margin REAL,
        revenue_growth REAL,
        free_cashflow REAL,
        health_score INTEGER,
        last_updated TEXT,
        held_percent_institutions REAL,
        short_percent_of_float REAL
    )
    """)
    
    # Run migration checks to add new columns to company_fundamentals if they do not exist
    cursor.execute("PRAGMA table_info(company_fundamentals)")
    cf_columns = [col[1] for col in cursor.fetchall()]
    if "held_percent_institutions" not in cf_columns:
        cursor.execute("ALTER TABLE company_fundamentals ADD COLUMN held_percent_institutions REAL")
    if "short_percent_of_float" not in cf_columns:
        cursor.execute("ALTER TABLE company_fundamentals ADD COLUMN short_percent_of_float REAL")
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        transaction_id TEXT PRIMARY KEY,
        ticker TEXT,
        prediction_timestamp TEXT,
        predicted_yield REAL,
        predicted_target_price REAL,
        recommended_stop_loss REAL,
        FOREIGN KEY (transaction_id) REFERENCES sentiment_reports (transaction_id)
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS market_regime (
        transaction_id TEXT PRIMARY KEY,
        timestamp TEXT,
        spy_above_ema200 INTEGER,
        vix_high INTEGER,
        FOREIGN KEY (transaction_id) REFERENCES sentiment_reports (transaction_id)
    )
    """)
    
    conn.commit()
    conn.close()

    # 2. Deduplication Cache DB
    logger.info(f"Initializing Cache DB: {CACHE_DB_NAME}")
    conn_cache = sqlite3.connect(CACHE_DB_NAME)
    cursor_cache = conn_cache.cursor()
    cursor_cache.execute("""
    CREATE TABLE IF NOT EXISTS headline_cache (
        md5_hash TEXT PRIMARY KEY,
        created_at TEXT
    )
    """)
    conn_cache.commit()
    conn_cache.close()


def check_and_cache_headline(headline: str) -> bool:
    """Check if the headline is a duplicate. Returns True if duplicate, False otherwise."""
    h = hashlib.md5(headline.encode("utf-8")).hexdigest()
    conn = sqlite3.connect(CACHE_DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute("SELECT created_at FROM headline_cache WHERE md5_hash = ?", (h,))
    row = cursor.fetchone()
    
    now = datetime.now(timezone.utc)
    if row:
        created_at = datetime.fromisoformat(row[0])
        if now - created_at < timedelta(hours=24):
            conn.close()
            return True  # Duplicate and within 24h
            
        # Update timestamp for older cache
        cursor.execute("UPDATE headline_cache SET created_at = ? WHERE md5_hash = ?", (now.isoformat(), h))
        conn.commit()
        conn.close()
        return False
    else:
        cursor.execute("INSERT INTO headline_cache (md5_hash, created_at) VALUES (?, ?)", (h, now.isoformat()))
        conn.commit()
        conn.close()
        return False


def is_url_already_processed(url: str) -> bool:
    """Check if the URL already exists in the relational reports database."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM sentiment_reports WHERE url = ?", (url,))
    row = cursor.fetchone()
    conn.close()
    return row is not None


# --- QUANTITATIVE ANALYSIS HELPERS ---

def calculate_rsi(series: pd.Series, period: int = 14) -> float:
    if len(series) < period + 1:
        return 50.0 # Default neutral
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    # Calculate Wilder's EMA
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    
    # Avoid division by zero
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0).iloc[-1]

def calculate_ema(series: pd.Series, span: int) -> float:
    if len(series) < span:
        return series.iloc[-1] if len(series) > 0 else 0.0
    ema = series.ewm(span=span, adjust=False).mean()
    return ema.iloc[-1]

def calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period + 1:
        return 0.0
    high = df['High']
    low = df['Low']
    close = df['Close']
    
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    # Wilder's smoothing for ATR
    atr = tr.ewm(alpha=1/period, adjust=False).mean()
    return atr.iloc[-1]


def run_technical_analysis(transaction_id: str, ticker: str):
    """Fetch history, compute RSI, EMA, ATR, and save to technical_signals table."""
    logger.info(f"Running Technical Analysis Agent for {ticker}...")
    try:
        # 1. Fetch 15m historical data for RSI
        data_15m = yf.download(ticker, period="5d", interval="15m", progress=False)
        if data_15m.empty:
            logger.warning(f"No 15m price history for {ticker}. Skipping TA.")
            return None
            
        # 2. Fetch daily history for EMA/ATR
        data_1d = yf.download(ticker, period="1y", interval="1d", progress=False)
        if data_1d.empty:
            logger.warning(f"No daily price history for {ticker}. Skipping TA.")
            return None
            
        close_15m = data_15m['Close']
        if isinstance(close_15m, pd.DataFrame):
            close_15m = close_15m.iloc[:, 0] if close_15m.ndim > 1 else close_15m
            
        close_1d = data_1d['Close']
        if isinstance(close_1d, pd.DataFrame):
            close_1d = close_1d.iloc[:, 0] if close_1d.ndim > 1 else close_1d
            
        rsi = calculate_rsi(close_15m, 14)
        ema_20 = calculate_ema(close_1d, 20)
        ema_50 = calculate_ema(close_1d, 50)
        ema_200 = calculate_ema(close_1d, 200)
        atr = calculate_atr(data_1d, 14)
        
        logger.info(f"TA calculated for {ticker}: RSI={rsi:.2f}, EMA_20={ema_20:.2f}, ATR={atr:.2f}")
        
        # Save to DB
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        now = datetime.now(timezone.utc).isoformat()
        cursor.execute("""
        INSERT OR REPLACE INTO technical_signals (
            transaction_id, ticker, timestamp, rsi_14, ema_20, ema_50, ema_200, atr
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (transaction_id, ticker, now, float(rsi), float(ema_20), float(ema_50), float(ema_200), float(atr)))
        conn.commit()
        conn.close()
        
    except Exception as e:
        logger.error(f"Failed to run technical analysis for {ticker}: {e}", exc_info=True)


def run_market_regime(transaction_id: str, as_of_date: datetime = None) -> Tuple[int, int]:
    """Fetch SPY and VIX, calculate regime indicators, and save to market_regime table."""
    logger.info("Running Market Regime Agent...")
    try:
        if as_of_date is None:
            as_of_date = datetime.now(timezone.utc)
        if as_of_date.tzinfo is None:
            as_of_date = as_of_date.replace(tzinfo=timezone.utc)
        as_of_date_naive = as_of_date.astimezone(timezone.utc).replace(tzinfo=None)
        
        # 1. Fetch SPY daily history for 1 year (to calculate 200 EMA)
        start_date = as_of_date_naive - timedelta(days=365)
        df_spy = yf.download("SPY", start=start_date.strftime("%Y-%m-%d"), end=(as_of_date_naive + timedelta(days=1)).strftime("%Y-%m-%d"), progress=False)
        
        spy_above_ema200 = 1 # Bullish default
        if not df_spy.empty and len(df_spy) >= 200:
            close_spy = df_spy['Close']
            if close_spy.ndim > 1:
                close_spy = close_spy.iloc[:, 0]
            if close_spy.index.tz is not None:
                close_spy.index = close_spy.index.tz_convert("UTC").tz_localize(None)
            
            closest_idx = (close_spy.index.to_series() - as_of_date_naive).abs().idxmin()
            close_subset = close_spy.loc[:closest_idx]
            if len(close_subset) >= 200:
                ema200 = close_subset.ewm(span=200, adjust=False).mean().iloc[-1]
                spy_price = float(close_subset.iloc[-1])
                spy_above_ema200 = 1 if spy_price > ema200 else 0
                
        # 2. Fetch VIX daily history
        df_vix = yf.download("^VIX", start=(as_of_date_naive - timedelta(days=5)).strftime("%Y-%m-%d"), end=(as_of_date_naive + timedelta(days=1)).strftime("%Y-%m-%d"), progress=False)
        vix_high = 0 # Low fear default
        if not df_vix.empty:
            close_vix = df_vix['Close']
            if close_vix.ndim > 1:
                close_vix = close_vix.iloc[:, 0]
            if close_vix.index.tz is not None:
                close_vix.index = close_vix.index.tz_convert("UTC").tz_localize(None)
            closest_idx = (close_vix.index.to_series() - as_of_date_naive).abs().idxmin()
            vix_val = float(close_vix.loc[closest_idx])
            vix_high = 1 if vix_val > 20.0 else 0
            
        logger.info(f"Market Regime calculated: spy_above_ema200={spy_above_ema200}, vix_high={vix_high}")
        
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute("""
        INSERT OR REPLACE INTO market_regime (
            transaction_id, timestamp, spy_above_ema200, vix_high
        ) VALUES (?, ?, ?, ?)
        """, (transaction_id, as_of_date_naive.isoformat(), spy_above_ema200, vix_high))
        conn.commit()
        conn.close()
        return spy_above_ema200, vix_high
        
    except Exception as e:
        logger.error(f"Failed to run market regime analysis: {e}", exc_info=True)
        return 1, 0

def run_fundamental_analysis(ticker: str) -> int:
    """Fetch fundamental data from yfinance, compute Health Score, and cache it for 90 days."""
    logger.info(f"Running Fundamental Analysis Agent for {ticker}...")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT health_score, last_updated FROM company_fundamentals WHERE ticker = ?", (ticker,))
        row = cursor.fetchone()
        now = datetime.now(timezone.utc)
        
        if row:
            try:
                last_updated = datetime.fromisoformat(row[1])
                if now - last_updated < timedelta(days=90):
                    logger.info(f"Using cached fundamental Health Score for {ticker}: {row[0]}")
                    return row[0]
            except Exception:
                pass # Fallback to refetch if parse fails
                
        # Fetch fresh data
        t = yf.Ticker(ticker)
        info = t.info or {}
        
        debt_to_equity = info.get("debtToEquity")
        gross_margin = info.get("grossMargins")
        profit_margin = info.get("profitMargins")
        revenue_growth = info.get("revenueGrowth")
        free_cashflow = info.get("freeCashflow") or info.get("operatingCashflow")
        held_percent_institutions = info.get("heldPercentInstitutions")
        short_percent_of_float = info.get("shortPercentOfFloat")
        
        # Scoring Algorithm (0-100)
        score = 0
        
        # 1. Debt-to-Equity (max 20 points)
        if debt_to_equity is None:
            score += 10
        elif debt_to_equity <= 50:
            score += 20
        elif debt_to_equity <= 100:
            score += 15
        elif debt_to_equity <= 200:
            score += 8
        else:
            score += 2
            
        # 2. Gross Margin (max 20 points)
        if gross_margin is None:
            score += 10
        elif gross_margin >= 0.50:
            score += 20
        elif gross_margin >= 0.30:
            score += 15
        elif gross_margin >= 0.10:
            score += 8
        else:
            score += 2
            
        # 3. Profit Margin (max 20 points)
        if profit_margin is None:
            score += 10
        elif profit_margin >= 0.15:
            score += 20
        elif profit_margin >= 0.05:
            score += 15
        elif profit_margin >= 0.0:
            score += 8
        else:
            score += 2
            
        # 4. Revenue Growth YoY (max 20 points)
        if revenue_growth is None:
            score += 10
        elif revenue_growth >= 0.20:
            score += 20
        elif revenue_growth >= 0.05:
            score += 15
        elif revenue_growth >= 0.0:
            score += 8
        else:
            score += 2
            
        # 5. Free Cash Flow (max 20 points)
        if free_cashflow is None:
            score += 10
        elif free_cashflow > 0:
            score += 20
        else:
            score += 5
            
        logger.info(f"Fundamental Analysis for {ticker}: Health Score={score}/100")
        
        # Save to DB
        cursor.execute("""
        INSERT OR REPLACE INTO company_fundamentals (
            ticker, debt_to_equity, gross_margin, profit_margin, revenue_growth, free_cashflow, health_score, last_updated,
            held_percent_institutions, short_percent_of_float
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ticker,
            float(debt_to_equity) if debt_to_equity is not None else None,
            float(gross_margin) if gross_margin is not None else None,
            float(profit_margin) if profit_margin is not None else None,
            float(revenue_growth) if revenue_growth is not None else None,
            float(free_cashflow) if free_cashflow is not None else None,
            score,
            now.isoformat(),
            float(held_percent_institutions) if held_percent_institutions is not None else None,
            float(short_percent_of_float) if short_percent_of_float is not None else None
        ))
        conn.commit()
        return score
        
    except Exception as e:
        logger.error(f"Failed to run fundamental analysis for {ticker}: {e}", exc_info=True)
        return 50 # Default middle-ground health score on error
    finally:
        conn.close()


def log_initial_trade_outcome(transaction_id: str, ticker: str, entry_price: float, entry_time: datetime):
    """Write the initial entry record to the trade_outcomes table."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    try:
        cursor.execute("""
        INSERT OR REPLACE INTO trade_outcomes (
            transaction_id, ticker, entry_timestamp, entry_price, last_updated
        ) VALUES (?, ?, ?, ?, ?)
        """, (transaction_id, ticker, entry_time.isoformat(), entry_price, datetime.now(timezone.utc).isoformat()))
        conn.commit()
    except Exception as e:
        logger.error(f"Failed to log initial trade outcome: {e}")
    finally:
        conn.close()


def adjust_weekend_time(dt: datetime) -> datetime:
    """If datetime is on Saturday or Sunday, advance it to Monday morning 16:00 UTC (12:00 PM EST)."""
    if dt.weekday() == 5: # Saturday
        return (dt + timedelta(days=2)).replace(hour=16, minute=0, second=0, microsecond=0)
    elif dt.weekday() == 6: # Sunday
        return (dt + timedelta(days=1)).replace(hour=16, minute=0, second=0, microsecond=0)
    return dt

def fetch_historical_price_at(ticker: str, target_time: datetime) -> Optional[float]:
    """Fetch the closest closing price at the target datetime."""
    # Ensure naive UTC datetimes for comparison and index math
    if target_time.tzinfo is None:
        target_time = target_time.replace(tzinfo=timezone.utc)
    target_time = target_time.astimezone(timezone.utc).replace(tzinfo=None)
    
    # Adjust weekend times to Monday morning
    target_time = adjust_weekend_time(target_time)
    
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if target_time > now:
        return None
    
    if now - target_time < timedelta(days=7):
        interval = "1m"
        start_t = target_time - timedelta(minutes=5)
        end_t = target_time + timedelta(minutes=5)
    elif now - target_time < timedelta(days=29):
        interval = "5m"
        start_t = target_time - timedelta(minutes=15)
        end_t = target_time + timedelta(minutes=15)
    else:
        interval = "1h"
        start_t = target_time - timedelta(hours=6)
        end_t = target_time + timedelta(hours=6)
        
    try:
        # Download price history around target_time
        df = yf.download(
            ticker,
            start=start_t.strftime("%Y-%m-%d"),
            end=(end_t + timedelta(days=1)).strftime("%Y-%m-%d"),
            interval=interval,
            progress=False
        )
        if df.empty:
            # Fall back to daily close if intraday is not available
            df_daily = yf.download(ticker, start=target_time.strftime("%Y-%m-%d"), end=(target_time + timedelta(days=2)).strftime("%Y-%m-%d"), progress=False)
            if not df_daily.empty:
                close_col = df_daily['Close']
                if close_col.ndim > 1:
                    close_col = close_col.iloc[:, 0]
                return float(close_col.iloc[0])
            return None
            
        # Ensure df index is timezone-naive UTC for comparison/subtraction
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
            
        close_col = df['Close']
        if close_col.ndim > 1:
            close_col = close_col.iloc[:, 0]
            
        # Find closest row by index timestamp
        closest_idx = (df.index.to_series() - target_time).abs().idxmin()
        return float(close_col.loc[closest_idx])
    except Exception as e:
        logger.warning(f"Error fetching historical price for {ticker} at {target_time}: {e}")
        return None


def is_ticker_invalid(ticker: str) -> bool:
    """Check if a ticker is known invalid or has no historical data on Yahoo Finance."""
    known_invalid = {"LUXSHARE", "OPENAI", "HXSCL", "SKHY", "SKHYNIX", "SAMSUNG"}
    if ticker.upper() in known_invalid:
        return True
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="1d")
        return hist.empty
    except Exception:
        return True


def fetch_daily_low_high(ticker: str, entry_time: datetime) -> Tuple[Optional[float], Optional[float]]:
    """Download daily Low and High for the entry day to calculate drawdown/peak returns."""
    try:
        start_t = entry_time.strftime("%Y-%m-%d")
        end_t = (entry_time + timedelta(days=2)).strftime("%Y-%m-%d")
        df = yf.download(ticker, start=start_t, end=end_t, progress=False)
        if not df.empty:
            low_col = df['Low']
            high_col = df['High']
            if low_col.ndim > 1:
                low_col = low_col.iloc[:, 0]
            if high_col.ndim > 1:
                high_col = high_col.iloc[:, 0]
            return float(low_col.iloc[0]), float(high_col.iloc[0])
    except Exception as e:
        logger.warning(f"Error fetching daily low/high for {ticker}: {e}")
    return None, None


def update_pending_price_outcomes():
    """Scan outcomes table and retrospectively fill missing +15m, +1h, +1d, +5d prices."""
    logger.info("Scanning for pending trade outcomes to update...")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    try:
        # Fetch rows where at least one outcome price or drawdown is missing
        cursor.execute("""
        SELECT transaction_id, ticker, entry_timestamp, entry_price,
               price_15m, price_1h, price_1d, price_5d, max_drawdown_1d
        FROM trade_outcomes
        WHERE price_15m IS NULL OR price_1h IS NULL OR price_1d IS NULL OR price_5d IS NULL OR max_drawdown_1d IS NULL
        """)
        rows = cursor.fetchall()
        if not rows:
            logger.info("No pending trade outcomes found.")
            return
            
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        
        for row in rows:
            tx_id, ticker, entry_ts_str, entry_price, p15m, p1h, p1d, p5d, p_drawdown = row
            try:
                # Parse robustly by stripping 'Z' and any '+00:00' timezone offsets
                clean_ts = entry_ts_str.replace("Z", "").split("+")[0]
                entry_time = datetime.fromisoformat(clean_ts)
                if entry_time.tzinfo is None:
                    entry_time = entry_time.replace(tzinfo=timezone.utc)
                entry_time = entry_time.astimezone(timezone.utc).replace(tzinfo=None)
            except Exception as pe:
                logger.warning(f"Failed to parse entry timestamp '{entry_ts_str}': {pe}")
                continue
                
            # Map invalid/index tickers
            if ticker == "SPX":
                ticker = "SPY"
            elif is_ticker_invalid(ticker):
                updates_inv = {
                    'price_15m': 0.0, 'pct_change_15m': 0.0,
                    'price_1h': 0.0, 'pct_change_1h': 0.0,
                    'price_1d': 0.0, 'pct_change_1d': 0.0,
                    'price_5d': 0.0, 'pct_change_5d': 0.0,
                    'max_drawdown_1d': 0.0
                }
                fields = ", ".join([f"{k} = ?" for k in updates_inv.keys()])
                params = list(updates_inv.values()) + [tx_id]
                cursor.execute(f"UPDATE trade_outcomes SET {fields} WHERE transaction_id = ?", params)
                conn.commit()
                logger.info(f"Marked invalid ticker {ticker} (TX: {tx_id}) outcomes as 0.0 to stop queries.")
                continue

            # Self-cleaning mechanism for stale pending outcomes
            stale_updates = {}
            if p15m is None and now - entry_time > timedelta(days=7):
                stale_updates['price_15m'] = 0.0
                stale_updates['pct_change_15m'] = 0.0
            if p1h is None and now - entry_time > timedelta(days=7):
                stale_updates['price_1h'] = 0.0
                stale_updates['pct_change_1h'] = 0.0
            if p1d is None and now - entry_time > timedelta(days=14):
                stale_updates['price_1d'] = 0.0
                stale_updates['pct_change_1d'] = 0.0
            if p5d is None and now - entry_time > timedelta(days=30):
                stale_updates['price_5d'] = 0.0
                stale_updates['pct_change_5d'] = 0.0
            if p_drawdown is None and now - entry_time > timedelta(days=14):
                stale_updates['max_drawdown_1d'] = 0.0

            if stale_updates:
                fields = ", ".join([f"{k} = ?" for k in stale_updates.keys()])
                params = list(stale_updates.values()) + [tx_id]
                cursor.execute(f"UPDATE trade_outcomes SET {fields} WHERE transaction_id = ?", params)
                conn.commit()
                logger.info(f"Cleaned up stale pending outcomes for {ticker} (TX: {tx_id}) older than threshold.")
                if 'price_15m' in stale_updates: p15m = 0.0
                if 'price_1h' in stale_updates: p1h = 0.0
                if 'price_1d' in stale_updates: p1d = 0.0
                if 'price_5d' in stale_updates: p5d = 0.0
                if 'max_drawdown_1d' in stale_updates: p_drawdown = 0.0

            updates = {}
            
            # Check 15m (after 15 mins)
            if p15m is None and now >= entry_time + timedelta(minutes=15):
                t_15m = entry_time + timedelta(minutes=15)
                price = fetch_historical_price_at(ticker, t_15m)
                if price:
                    updates['price_15m'] = price
                    updates['pct_change_15m'] = round(((price - entry_price) / entry_price) * 100, 2) if entry_price else 0.0
                    
            # Check 1h (after 1 hour)
            if p1h is None and now >= entry_time + timedelta(hours=1):
                t_1h = entry_time + timedelta(hours=1)
                price = fetch_historical_price_at(ticker, t_1h)
                if price:
                    updates['price_1h'] = price
                    updates['pct_change_1h'] = round(((price - entry_price) / entry_price) * 100, 2) if entry_price else 0.0
                    
            # Check 1d (after 1 day)
            if p1d is None and now >= entry_time + timedelta(days=1):
                t_1d = entry_time + timedelta(days=1)
                price = fetch_historical_price_at(ticker, t_1d)
                if price:
                    updates['price_1d'] = price
                    updates['pct_change_1d'] = round(((price - entry_price) / entry_price) * 100, 2) if entry_price else 0.0
                    
            # Check 5d (after 5 days)
            if p5d is None and now >= entry_time + timedelta(days=5):
                t_5d = entry_time + timedelta(days=5)
                price = fetch_historical_price_at(ticker, t_5d)
                if price:
                    updates['price_5d'] = price
                    updates['pct_change_5d'] = round(((price - entry_price) / entry_price) * 100, 2) if entry_price else 0.0
                    
            # Check Max Drawdown (after 1 day)
            if p_drawdown is None and now >= entry_time + timedelta(days=1):
                low_price, _ = fetch_daily_low_high(ticker, entry_time)
                if low_price is not None:
                    drawdown_pct = round(((low_price - entry_price) / entry_price) * 100, 2) if entry_price else 0.0
                    updates['max_drawdown_1d'] = drawdown_pct
                    
            if updates:
                # Construct dynamic update query
                set_clauses = []
                params = []
                for col, val in updates.items():
                    set_clauses.append(f"{col} = ?")
                    params.append(val)
                set_clauses.append("last_updated = ?")
                params.append(now.isoformat())
                params.append(tx_id)
                
                query = f"UPDATE trade_outcomes SET {', '.join(set_clauses)} WHERE transaction_id = ?"
                cursor.execute(query, params)
                logger.info(f"Updated trade outcome for {ticker} (TX: {tx_id[:8]}): {updates}")
                
        conn.commit()
    except Exception as e:
        logger.error(f"Failed to update pending price outcomes: {e}", exc_info=True)
    finally:
        conn.close()


def save_pipeline_output(scout: ScoutOutput, sentinel: SentinelOutput):
    """Save the consolidated outputs of the pipeline to the relational SQLite tables."""
    logger.info(f"Saving transaction {scout.transaction_id} to database...")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    try:
        # Insert parent report
        cursor.execute("""
        INSERT INTO sentiment_reports (
            transaction_id, ticker, company_name, discovered_timestamp, article_timestamp,
            source_domain, url, headline, catalyst_type, sentiment_score, manipulation_risk,
            reasoning_summary, impact_magnitude, impact_horizon, credibility_score, surprise_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(scout.transaction_id),
            scout.ticker,
            scout.company_name,
            scout.discovered_timestamp.isoformat(),
            scout.article_timestamp.isoformat(),
            scout.source_domain,
            scout.url,
            scout.headline,
            scout.catalyst_type,
            sentinel.sentiment_score,
            1 if sentinel.manipulation_risk else 0,
            sentinel.reasoning_summary,
            sentinel.impact_magnitude,
            sentinel.impact_horizon,
            sentinel.credibility_score,
            sentinel.surprise_score
        ))
        
        # Insert child impacts
        for impact in sentinel.company_impacts:
            cursor.execute("""
            INSERT INTO company_impacts (
                transaction_id, ticker, company_name, impact_direction, impact_directness, explanation
            ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                str(scout.transaction_id),
                impact.ticker,
                impact.company_name,
                impact.impact_direction,
                impact.impact_directness,
                impact.explanation
            ))
            
        conn.commit()
        logger.info(f"Successfully committed transaction {scout.transaction_id} to database.")
    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to save transaction {scout.transaction_id}: {str(e)}")
        raise e
    finally:
        conn.close()


# --- MODULE A: THE MARKET SCOUT AGENT ---

def extract_domain(url: str) -> str:
    try:
        parsed = urlparse(url)
        return parsed.netloc or "unknown"
    except Exception:
        return "unknown"


def parse_rfc822_date(date_str: str) -> Optional[datetime]:
    formats = [
        "%a, %d %b %Y %H:%M:%S %Z",
        "%a, %d %b %Y %H:%M:%S %z",
        "%d %b %Y %H:%M:%S %Z",
        "%d %b %Y %H:%M:%S %z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S"
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(date_str, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return None


def fetch_rss_headlines(feed_url: str) -> List[dict]:
    """Fetch and parse general RSS newswire headlines."""
    logger.info(f"Fetching RSS headlines from: {feed_url}")
    try:
        from curl_cffi import requests
        response = requests.get(feed_url, impersonate="chrome", timeout=10)
        response.raise_for_status()
        xml_data = response.content
            
        root = ET.fromstring(xml_data)
        items = []
        for item in root.findall(".//item"):
            title = item.find("title")
            link = item.find("link")
            pub_date = item.find("pubDate")
            
            title_text = title.text.strip() if title is not None and title.text else ""
            link_text = link.text.strip() if link is not None and link.text else ""
            
            article_time = None
            if pub_date is not None and pub_date.text:
                article_time = parse_rfc822_date(pub_date.text.strip())
                
            if title_text and link_text:
                items.append({
                    "title": title_text,
                    "link": link_text,
                    "pub_time": article_time or datetime.now(timezone.utc)
                })
        logger.info(f"Extracted {len(items)} items from feed: {feed_url}")
        return items
    except Exception as e:
        logger.error(f"Failed to fetch/parse RSS from {feed_url}: {e}")
        return []


def parse_index_news(news_list: list) -> List[dict]:
    """Helper to parse index news formats from yfinance."""
    items = []
    for item in news_list:
        content = item.get("content")
        if not content:
            continue
        title = content.get("title", "")
        pub_date_str = content.get("pubDate", "")
        
        canon_url = content.get("canonicalUrl", {})
        link = canon_url.get("url", "") if isinstance(canon_url, dict) else ""
        if not link:
            click_through = content.get("clickThroughUrl", {})
            link = click_through.get("url", "") if isinstance(click_through, dict) else ""
            
        if not title or not link:
            continue
            
        try:
            pub_time = datetime.fromisoformat(pub_date_str.replace("Z", "+00:00"))
        except Exception:
            pub_time = datetime.now(timezone.utc)
            
        items.append({
            "title": title,
            "link": link,
            "pub_time": pub_time
        })
    return items


async def run_batch_scout_filter(candidates: List[dict]) -> List[ScoutOutput]:
    """Sends candidate articles in batch to gemini-2.5-flash for catalyst classification & ticker extraction."""
    if not candidates:
        return []
        
    logger.info(f"Running batch Scout LLM filter on {len(candidates)} candidate articles...")
    
    formatted_articles = []
    for idx, item in enumerate(candidates):
        formatted_articles.append(
            f"Index: {idx}\nHeadline: {item['title']}\nURL: {item['link']}\nTimestamp: {item['pub_time'].isoformat()}"
        )
    articles_text = "\n\n".join(formatted_articles)
    
    prompt = f"""
    Analyze the following list of news articles. 
    
    Your goal is to identify any high-impact corporate catalysts. A high-impact corporate catalyst is defined as:
    - Earnings releases (beat, miss, or guidance changes)
    - Mergers & Acquisitions (M&A) or buyouts
    - Major contract wins, deals, or strategic partnerships
    - Major product launches or tech developments
    - Restructuring, layoffs, or executive changes
    - Favorable or unfavorable regulatory/court rulings
    - Upgrades or downgrades by major analysts
    - Dividend announcements or share buyback programs
    
    Exclude general market recaps, generic stock charts, option flow summaries, and generic trading updates.
    
    For each valid catalyst:
    1. Determine the standard stock ticker symbol (e.g. MSFT, AAPL, AMZN, TSLA) of the primarily impacted company. If the ticker is not mentioned in the headline, deduce it from the company name.
    2. Retrieve the company name.
    3. Identify the catalyst type.
    4. Provide a brief 1-sentence justification.
    
    Articles to evaluate:
    {articles_text}
    """
    
    # Initialize the Gemini Client
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if api_key:
        client = Client(api_key=api_key, http_options={"timeout": 30000})
    else:
        client = Client(vertexai=True, location="global", http_options={"timeout": 30000})
        
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ScoutBatchFilter,
        temperature=0.0,
    )
    
    try:
        response = await asyncio.to_thread(
            client.models.generate_content,
            model="gemini-2.5-flash",
            contents=prompt,
            config=config
        )
        
        batch_output = ScoutBatchFilter.model_validate_json(response.text)
        
        scout_outputs = []
        now = datetime.now(timezone.utc)
        
        # Map matching results back to ScoutOutput
        for match in batch_output.matches:
            matching_cand = None
            for cand in candidates:
                if cand['title'] == match.headline or cand['link'] == match.url:
                    matching_cand = cand
                    break
                    
            article_time = matching_cand['pub_time'] if matching_cand else now
            
            scout_out = ScoutOutput(
                transaction_id=uuid.uuid4(),
                ticker=match.ticker.upper(),
                company_name=match.company_name,
                discovered_timestamp=now,
                article_timestamp=article_time,
                source_domain=extract_domain(match.url),
                url=match.url,
                headline=match.headline,
                catalyst_type=match.catalyst_type
            )
            scout_outputs.append(scout_out)
            logger.info(f"Scout LLM Discovered Catalyst: {match.ticker} | Catalyst: {match.catalyst_type} | Headline: '{match.headline}'")
            
        return scout_outputs
        
    except Exception as e:
        logger.error(f"Failed to execute batch Scout LLM filter: {e}. Falling back to individual candidate analysis...", exc_info=False)
        fallback_outputs = []
        for cand in candidates:
            prompt_single = f"""
            Analyze the following news article.
            
            Your goal is to identify if it represents a high-impact corporate catalyst (earnings, merger, acquisition, contract, partnership, product launch, restructure, regulatory ruling, dividend, or upgrade/downgrade).
            
            Exclude general market recaps, generic stock charts, option flow summaries, and generic trading updates.
            
            Article to evaluate:
            Headline: {cand['title']}
            URL: {cand['link']}
            Timestamp: {cand['pub_time'].isoformat()}
            """
            try:
                response_single = await asyncio.to_thread(
                    client.models.generate_content,
                    model="gemini-2.5-flash",
                    contents=prompt_single,
                    config=config
                )
                single_output = ScoutBatchFilter.model_validate_json(response_single.text)
                for match in single_output.matches:
                    scout_out = ScoutOutput(
                        transaction_id=uuid.uuid4(),
                        ticker=match.ticker.upper(),
                        company_name=match.company_name,
                        discovered_timestamp=datetime.now(timezone.utc),
                        article_timestamp=cand['pub_time'],
                        source_domain=extract_domain(match.url),
                        url=match.url,
                        headline=match.headline,
                        catalyst_type=match.catalyst_type
                    )
                    fallback_outputs.append(scout_out)
                    logger.info(f"Fallback Scout LLM Discovered Catalyst: {match.ticker} | Catalyst: {match.catalyst_type} | Headline: '{match.headline}'")
            except Exception as single_err:
                logger.error(f"Failed to process individual fallback candidate '{cand['title']}': {single_err}")
                
        return fallback_outputs


def scan_top_gainers() -> List[str]:
    """Scan a basket of highly active/volatile stocks to find the top movers (both gainers and losers) today."""
    active_basket = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "AVGO", "NFLX", "AMD",
        "PLTR", "SOFI", "LCID", "SLS", "MRNA", "IBRX", "DKNG", "FROG", "FDS", "BFLY",
        "ABCL", "FIG", "NOW", "GWRE", "BB", "SQ", "COIN", "MARA", "RIOT", "BABA",
        "NIO", "PTON", "HOOD", "SNAP"
    ]
    logger.info(f"Scanning basket of {len(active_basket)} active stocks for top movers (gainers and losers)...")
    try:
        # Download 2 days of daily history for the entire basket
        tickers_str = " ".join(active_basket)
        data = yf.download(tickers_str, period="2d", group_by="ticker", progress=False)
        
        gainer_tickers = []
        for ticker in active_basket:
            try:
                if ticker in data:
                    ticker_data = data[ticker]
                else:
                    continue
                close_prices = ticker_data['Close']
                if len(close_prices) >= 2:
                    p0 = close_prices.iloc[-2]
                    p1 = close_prices.iloc[-1]
                    if p0 > 0:
                        pct_change = ((p1 - p0) / p0) * 100
                        gainer_tickers.append((ticker, pct_change))
            except Exception:
                continue
                
        # Sort descending by performance
        gainer_tickers.sort(key=lambda x: x[1], reverse=True)
        
        # Get top 5 gainers (positive change)
        top_gainers = [t[0] for t in gainer_tickers if t[1] > 0.0][:5]
        
        # Get top 5 losers (negative change)
        top_losers = [t[0] for t in reversed(gainer_tickers) if t[1] < 0.0][:5]
        
        # Combine them
        top_movers = list(set(top_gainers + top_losers))
        
        if top_movers:
            logger.info(f"Discovered top movers: {top_movers} (Gainers: {top_gainers}, Losers: {top_losers})")
            return top_movers
    except Exception as e:
        logger.warning(f"Failed to scan top movers dynamically: {e}")
        
    # Fallback default list if scanner fails or returns empty (e.g. weekends/holidays)
    fallback = ["MRNA", "SLS", "LCID", "DKNG", "NVDA", "AAPL", "PLTR", "IBRX"]
    logger.info(f"Using default active watchlist fallback: {fallback}")
    return fallback


async def run_market_scout(mode: Literal["PRE_MARKET", "INTRADAY", "SWING"]) -> List[ScoutOutput]:
    """Ticker-less market-wide discovery agent querying feeds and running batch filter gates."""
    logger.info(f"Running Market Scout Agent in {mode} mode (Ticker-less Market Scan)")
    
    # 1. Fetch Candidate Articles
    candidates = []
    
    # Ingest RSS newswires (Business Wire, PR Newswire)
    feeds = [
        "https://feed.businesswire.com/rss/home/?rss=1",
        "https://rss.prnewswire.com/prnewswire/news"
    ]
    for url in feeds:
        candidates.extend(fetch_rss_headlines(url))
        
    # Dynamic top-gainers targeted scan
    top_movers = scan_top_gainers()
    for ticker in top_movers:
        logger.info(f"Targeted news search for active mover: {ticker}")
        try:
            news_items = yf.Ticker(ticker).news
            candidates.extend(parse_index_news(news_items))
        except Exception as e:
            logger.warning(f"Failed to fetch targeted news for {ticker}: {e}")
            
    # Ingest yfinance general index feeds as a robust fallback
    try:
        indices = ["^GSPC", "^IXIC"]
        for idx in indices:
            idx_news = yf.Ticker(idx).news
            candidates.extend(parse_index_news(idx_news))
    except Exception as e:
        logger.warning(f"Failed to fetch Index news via yfinance: {e}")

    # Deduplicate candidate URLs list locally
    unique_candidates = []
    seen_urls = set()
    for cand in candidates:
        if cand['link'] not in seen_urls:
            seen_urls.add(cand['link'])
            unique_candidates.append(cand)

    logger.info(f"Ingested {len(unique_candidates)} raw candidate articles. Applying filters...")

    # Calculate lookback window (Gate 1)
    now = datetime.now(timezone.utc)
    if mode == "INTRADAY":
        lookback = timedelta(minutes=15)
    elif mode == "SWING":
        lookback = timedelta(hours=48)
    else:  # PRE_MARKET
        lookback = timedelta(hours=12)

    # Apply Gate 1 (Temporal) and Gate 3 (Headline Deduplication Cache check)
    filtered_candidates = []
    for cand in unique_candidates:
        # Gate 1: Temporal Validation
        if now - cand['pub_time'] > lookback:
            continue
            
        # Gate 3: Cryptographic Cache
        if check_and_cache_headline(cand['title']):
            continue
            
        filtered_candidates.append(cand)

    logger.info(f"{len(filtered_candidates)} candidates passed Gate 1 and Gate 3. Sending to Scout LLM...")

    # Run batch LLM pre-filter (Gate 2 - Catalyst & Ticker Discovery)
    # Process in batches of 10 to keep context window optimal
    scout_outputs = []
    for i in range(0, len(filtered_candidates), 10):
        batch = filtered_candidates[i:i+10]
        results = await run_batch_scout_filter(batch)
        scout_outputs.extend(results)

    return scout_outputs


# --- MODULE B: THE SENTIMENT SENTINEL AGENT ---

def extract_ticker_from_name(company_name: str) -> str:
    """Helper to extract clean ticker symbol from strings like 'Apple Inc. (AAPL)'."""
    match = re.search(r"\(([A-Z]{1,5})\)", company_name)
    if match:
        return match.group(1)
    words = re.findall(r"\b[A-Z]{1,5}\b", company_name)
    if words:
        return words[0]
    return "UNKNOWN"


async def run_sentiment_sentinel(scout: ScoutOutput) -> SentinelOutput:
    """Invokes the Sentiment Sentinel ADK Workflow on the scouted URL and parses the result."""
    logger.info(f"Invoking Sentiment Sentinel ADK Workflow for URL: {scout.url}")
    
    runner = InMemoryRunner(app=adk_app)
    session = await runner.session_service.create_session(
        app_name=adk_app.name, user_id="pipeline_user"
    )
    
    final_output = None
    async for event in runner.run_async(
        user_id="pipeline_user",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=scout.url)]),
    ):
        if event.output is not None:
            final_output = event.output
            
    session_loaded = await runner.session_service.get_session(
        app_name=adk_app.name, user_id="pipeline_user", session_id=session.id
    )
    analysis_dict = session_loaded.state.get("final_analysis") or final_output
    
    if not analysis_dict or not isinstance(analysis_dict, dict):
        logger.error(f"Sentinel Agent failed to produce structured analysis for {scout.url}.")
        raise ValueError("Invalid structured analysis output from ADK agent.")
        
    # Map the 1-10 ADK sentiment score to a -1.0 to 1.0 range
    raw_score = float(analysis_dict.get("sentiment_score", 5))
    mapped_score = round((raw_score - 5.5) / 4.5, 2)
    
    company_impacts = []
    raw_impacts = analysis_dict.get("company_impacts", [])
    for imp in raw_impacts:
        c_name = imp.get("company_name", "")
        c_ticker = extract_ticker_from_name(c_name)
        if c_ticker == "UNKNOWN":
            c_ticker = scout.ticker  # fallback
            
        company_impacts.append(
            CompanyImpact(
                ticker=c_ticker,
                company_name=c_name,
                impact_direction=imp.get("impact_direction", "neutral"),
                impact_directness=imp.get("impact_directness", "indirect"),
                explanation=imp.get("explanation", "")
            )
        )
        
    sentinel_out = SentinelOutput(
        sentiment_score=mapped_score,
        manipulation_risk=bool(analysis_dict.get("manipulation_risk", False)),
        reasoning_summary=analysis_dict.get("reasoning_summary", ""),
        impact_magnitude=analysis_dict.get("impact_magnitude", "medium"),
        impact_horizon=analysis_dict.get("impact_horizon", "swing"),
        credibility_score=int(analysis_dict.get("credibility_score", 50)),
        surprise_score=int(analysis_dict.get("surprise_score", 3)),
        impacted_industries=analysis_dict.get("impacted_industries", []),
        company_impacts=company_impacts
    )
    
    logger.info(f"Sentinel processed successfully! Mapped Score: {sentinel_out.sentiment_score} | Risk: {sentinel_out.manipulation_risk}")
    return sentinel_out


async def run_sentiment_sentinel_with_retry(scout: ScoutOutput, max_retries=3, delay_secs=15) -> SentinelOutput:
    """Wrapper that retries Sentinel execution on 429 rate limit exceptions."""
    for attempt in range(1, max_retries + 1):
        try:
            return await run_sentiment_sentinel(scout)
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                if attempt < max_retries:
                    logger.warning(f"Rate limit (429) hit on attempt {attempt}/{max_retries}. Retrying in {delay_secs}s...")
                    await asyncio.sleep(delay_secs)
                    continue
            raise e


# --- MAIN PIPELINE LOOP ---

async def main():
    logger.info("=== STARTING INTEGRATED STOCK TRADING PIPELINE ===")
    
    # 1. Initialize databases
    init_dbs()
    
    # Run retrospective tracker checks to update pending outcomes on startup
    update_pending_price_outcomes()
    
    # 2. Run Market Scout Agent (Market-wide search)
    scouted_articles = await run_market_scout(mode="PRE_MARKET")
    
    # Inject test mock articles if no active headlines are found (ensures end-to-end DB validation is always tested)
    if not scouted_articles:
        logger.info("No active articles passed the filters. Injecting mock news items to force verification loop.")
        now = datetime.now(timezone.utc)
        mock_items = [
            ScoutOutput(
                transaction_id=uuid.uuid4(),
                ticker="AAPL",
                company_name="Apple",
                discovered_timestamp=now,
                article_timestamp=now - timedelta(minutes=30),
                source_domain="finance.yahoo.com",
                url="https://finance.yahoo.com/news/apple-announces-massive-ai-partnership-12345.html",
                headline="Apple announces massive AI partnership contract with global servers",
                catalyst_type="partnership"
            ),
            ScoutOutput(
                transaction_id=uuid.uuid4(),
                ticker="NVDA",
                company_name="NVIDIA",
                discovered_timestamp=now,
                article_timestamp=now - timedelta(minutes=45),
                source_domain="finance.yahoo.com",
                url="https://finance.yahoo.com/news/nvidia-earnings-soar-past-estimates-67890.html",
                headline="NVIDIA earnings soar past analyst estimates amid chip growth surge",
                catalyst_type="earnings"
            )
        ]
        for item in mock_items:
            check_and_cache_headline(item.headline)
            scouted_articles.append(item)
            
    logger.info(f"Scout complete. Found {len(scouted_articles)} unique articles matching filters.")
    
    # 3. Process each article through Sentinel and write to Database
    success_count = 0
    for article in scouted_articles:
        logger.info(f"--- Processing Article: '{article.headline}' ({article.ticker}) ---")
        
        # Check permanent database cache (No Re-Scraping / No Token Waste)
        if is_url_already_processed(article.url):
            logger.info(f"Skipping article (URL already analyzed historically): '{article.url}'")
            success_count += 1
            continue
            
        try:
            sentinel_result = await run_sentiment_sentinel_with_retry(article)
            save_pipeline_output(article, sentinel_result)
            
            # Trigger Quantitative Multi-Agent Modules
            tx_id_str = str(article.transaction_id)
            run_technical_analysis(tx_id_str, article.ticker)
            run_fundamental_analysis(article.ticker)
            run_market_regime(tx_id_str, article.discovered_timestamp)
            
            # Capture current price for outcome tracking
            try:
                t_hist = yf.Ticker(article.ticker).history(period="1d")
                if not t_hist.empty:
                    close_col = t_hist['Close']
                    if close_col.ndim > 1:
                        close_col = close_col.iloc[:, 0]
                    entry_price = float(close_col.iloc[-1])
                else:
                    entry_price = 0.0
                log_initial_trade_outcome(tx_id_str, article.ticker, entry_price, article.discovered_timestamp)
            except Exception as pe:
                logger.warning(f"Failed to capture entry price for {article.ticker}: {pe}")
                
            success_count += 1
        except Exception as e:
            logger.error(f"Error processing article '{article.headline}': {e}", exc_info=True)
            continue
            
    logger.info(f"=== PIPELINE COMPLETE. Processed: {success_count}/{len(scouted_articles)} articles successfully ===")


if __name__ == "__main__":
    asyncio.run(main())
