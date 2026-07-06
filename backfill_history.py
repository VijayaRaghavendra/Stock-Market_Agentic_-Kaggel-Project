import sqlite3
import pandas as pd
import numpy as np
import os
import uuid
import logging
import asyncio
from datetime import datetime, timedelta, timezone
import yfinance as yf
from typing import List

import pipeline

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("HistoricalBackfiller")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(SCRIPT_DIR, "sentiment.db")

# Default basket of stocks to backfill
BASKET = ["AAPL", "NVDA", "MRNA", "DKNG", "FDS", "IBRX", "PLTR", "LCID"]

async def run_historical_technical_analysis(transaction_id: str, ticker: str, publish_time: datetime):
    """Download prices prior to publish_time, compute RSI, EMAs, ATR, and save to DB."""
    try:
        # Ensure publish_time is naive UTC for yfinance download queries
        if publish_time.tzinfo is not None:
            publish_time = publish_time.astimezone(timezone.utc).replace(tzinfo=None)
            
        start_15m = publish_time - timedelta(days=6)
        end_15m = publish_time + timedelta(days=1)
        
        start_1d = publish_time - timedelta(days=365)
        end_1d = publish_time + timedelta(days=1)
        
        # Download historical intraday/daily slices
        df_15m = yf.download(
            ticker, 
            start=start_15m.strftime("%Y-%m-%d"), 
            end=end_15m.strftime("%Y-%m-%d"), 
            interval="15m", 
            progress=False
        )
        df_1d = yf.download(
            ticker, 
            start=start_1d.strftime("%Y-%m-%d"), 
            end=end_1d.strftime("%Y-%m-%d"), 
            interval="1d", 
            progress=False
        )
        
        if df_15m.empty or df_1d.empty:
            logger.warning(f"Insufficient history to compute TA signals for {ticker} at {publish_time}")
            return None
            
        # Clean index timezone
        if df_15m.index.tz is not None:
            df_15m.index = df_15m.index.tz_convert("UTC").tz_localize(None)
        if df_1d.index.tz is not None:
            df_1d.index = df_1d.index.tz_convert("UTC").tz_localize(None)
            
        # Get subset prior to publish_time
        close_15m = df_15m['Close'].loc[:publish_time]
        if isinstance(close_15m, pd.DataFrame):
            close_15m = close_15m.iloc[:, 0]
            
        df_1d_subset = df_1d.loc[:publish_time]
        close_1d = df_1d_subset['Close']
        if isinstance(close_1d, pd.DataFrame):
            close_1d = close_1d.iloc[:, 0]
            
        rsi = pipeline.calculate_rsi(close_15m, 14)
        ema_20 = pipeline.calculate_ema(close_1d, 20)
        ema_50 = pipeline.calculate_ema(close_1d, 50)
        ema_200 = pipeline.calculate_ema(close_1d, 200)
        atr = pipeline.calculate_atr(df_1d_subset, 14)
        
        # Save to DB
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute("""
        INSERT OR REPLACE INTO technical_signals (
            transaction_id, ticker, timestamp, rsi_14, ema_20, ema_50, ema_200, atr
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (transaction_id, ticker, publish_time.isoformat(), float(rsi), float(ema_20), float(ema_50), float(ema_200), float(atr)))
        conn.commit()
        conn.close()
        logger.info(f"Historical TA logged for {ticker} at {publish_time}: RSI={rsi:.2f}")
        
    except Exception as e:
        logger.error(f"Failed to calculate historical TA for {ticker}: {e}")

async def backfill_news_article(ticker: str, company_name: str, article_info: dict):
    """Process a single historical news article through the full quantitative pipeline."""
    title = article_info.get("title")
    link = article_info.get("link")
    pub_time_raw = article_info.get("providerPublishTime")
    publisher = article_info.get("publisher", "Yahoo Finance")
    
    if not title or not link or not pub_time_raw:
        return False
        
    # Convert publish timestamp
    publish_time = datetime.fromtimestamp(pub_time_raw, timezone.utc)
    publish_time_naive = publish_time.replace(tzinfo=None)
    
    # 1. Check if already processed
    if pipeline.is_url_already_processed(link):
        logger.info(f"Article already processed. Skipping: '{title}'")
        return False
        
    logger.info(f"Processing historical catalyst: '{title}' ({ticker}) at {publish_time}")
    
    tx_id = uuid.uuid4()
    tx_id_str = str(tx_id)
    
    # 2. Run Sentiment Sentinel
    scout_item = pipeline.ScoutOutput(
        transaction_id=tx_id,
        ticker=ticker,
        company_name=company_name,
        discovered_timestamp=publish_time,
        article_timestamp=publish_time,
        source_domain=publisher,
        url=link,
        headline=title,
        catalyst_type="earnings" if "earnings" in title.lower() else "news"
    )
    
    try:
        # Run Sentinel LLM Analysis
        sentinel_result = await pipeline.run_sentiment_sentinel_with_retry(scout_item)
        pipeline.save_pipeline_output(scout_item, sentinel_result)
        
        # 3. Calculate technicals at that past timestamp
        await run_historical_technical_analysis(tx_id_str, ticker, publish_time)
        
        # 4. Run fundamental scoring
        pipeline.run_fundamental_analysis(ticker)
        
        # 5. Run market regime at that past timestamp
        pipeline.run_market_regime(tx_id_str, publish_time)
        
        # 6. Capture historical entry price (price closest to publication time)
        entry_price = pipeline.fetch_historical_price_at(ticker, publish_time) or 0.0
        pipeline.log_initial_trade_outcome(tx_id_str, ticker, entry_price, publish_time)
        
        return True
    except Exception as e:
        logger.error(f"Error backfilling article '{title}': {e}", exc_info=True)
        return False

async def main(max_articles: int = 15):
    """Fetch recent news from yfinance, process catalysts, and save them for training."""
    logger.info(f"=== STARTING HISTORICAL BACKFILL SYSTEM (Cap: {max_articles} articles) ===")
    pipeline.init_dbs()
    
    articles_processed = 0
    
    for ticker in BASKET:
        if articles_processed >= max_articles:
            break
            
        logger.info(f"Fetching news archive for {ticker}...")
        try:
            t = yf.Ticker(ticker)
            news_list = t.news or []
            if not news_list:
                logger.info(f"No news articles found for {ticker}.")
                continue
                
            # Filter and sort news (newest first)
            news_list = sorted(news_list, key=lambda x: x.get("providerPublishTime", 0), reverse=True)
            
            # Map ticker to company name
            company_name = pipeline.extract_ticker_from_name(ticker) or ticker
            
            for article in news_list:
                if articles_processed >= max_articles:
                    break
                    
                success = await backfill_news_article(ticker, company_name, article)
                if success:
                    articles_processed += 1
                    # Slight sleep to respect API rates
                    await asyncio.sleep(1)
                    
        except Exception as e:
            logger.error(f"Failed to fetch or backfill news for {ticker}: {e}")
            
    logger.info(f"=== BACKFILL COMPLETE. Loaded {articles_processed} historical records into the database. ===")
    
    # 7. Run retrospective price tracker checks to immediately populate outcomes for the backfilled news
    logger.info("Running retrospective Price Outcome Tracker to calculate returns for backfilled news...")
    pipeline.update_pending_price_outcomes()
    logger.info("Retrospective tracking completed.")

if __name__ == "__main__":
    # Run the backfiller with a max cap of 15 articles to prevent token waste
    asyncio.run(main(max_articles=15))
