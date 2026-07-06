import os
import sqlite3
import pytest
import asyncio
import pandas as pd
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pipeline
import backfill_history

@pytest.fixture(autouse=True)
def use_test_db(tmp_path, monkeypatch):
    test_db = os.path.join(tmp_path, "test_sentiment.db")
    monkeypatch.setattr(pipeline, "DB_NAME", test_db)
    monkeypatch.setattr(backfill_history, "DB_NAME", test_db)
    pipeline.init_dbs()
    yield test_db

@patch("yfinance.download")
def test_run_market_regime_bullish_low_vix(mock_download):
    # Mock SPY above 200 EMA and VIX <= 20
    # Create SPY dataset (250 rows to calculate 200 EMA)
    spy_dates = [datetime(2026, 6, 26) - timedelta(days=i) for i in range(250)]
    spy_dates.reverse()
    df_spy = pd.DataFrame(
        {'Close': [400.0 + i for i in range(250)]}, # Steadily rising -> price is above 200 EMA
        index=pd.DatetimeIndex(spy_dates)
    )
    
    # Create VIX dataset
    vix_dates = [datetime(2026, 6, 26) - timedelta(days=i) for i in range(5)]
    vix_dates.reverse()
    df_vix = pd.DataFrame(
        {'Close': [15.0 for _ in range(5)]}, # Low VIX
        index=pd.DatetimeIndex(vix_dates)
    )
    
    def download_side_effect(*args, **kwargs):
        ticker = args[0]
        if ticker == "SPY":
            return df_spy
        elif ticker == "^VIX":
            return df_vix
        return pd.DataFrame()
        
    mock_download.side_effect = download_side_effect
    
    target_time = datetime(2026, 6, 26, 12, 0, 0, tzinfo=timezone.utc)
    spy_above, vix_high = pipeline.run_market_regime("tx_test_regime", target_time)
    
    assert spy_above == 1
    assert vix_high == 0
    
    # Verify in DB
    conn = sqlite3.connect(pipeline.DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT spy_above_ema200, vix_high FROM market_regime WHERE transaction_id = 'tx_test_regime'")
    row = cursor.fetchone()
    conn.close()
    
    assert row is not None
    assert row[0] == 1
    assert row[1] == 0

@patch("yfinance.Ticker")
def test_run_fundamental_analysis_with_holdings(mock_ticker):
    # Mock yfinance to return info containing institutional holdings and short interest
    mock_ticker.return_value.info = {
        "debtToEquity": 45.0,
        "grossMargins": 0.55,
        "profitMargins": 0.18,
        "revenueGrowth": 0.25,
        "freeCashflow": 2500000,
        "heldPercentInstitutions": 0.78,
        "shortPercentOfFloat": 0.045
    }
    
    pipeline.run_fundamental_analysis("TICKER_HOLDINGS")
    
    # Check database
    conn = sqlite3.connect(pipeline.DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT health_score, held_percent_institutions, short_percent_of_float 
        FROM company_fundamentals WHERE ticker = 'TICKER_HOLDINGS'
    """)
    row = cursor.fetchone()
    conn.close()
    
    assert row is not None
    assert row[0] == 100 # Maximum health score matched
    assert row[1] == 0.78
    assert row[2] == 0.045

@patch("yfinance.download")
def test_run_historical_technical_analysis(mock_download):
    # Setup mock dataframes
    dates_15m = [datetime(2026, 6, 26, 12, 0) - timedelta(minutes=15 * i) for i in range(30)]
    dates_15m.reverse()
    df_15m = pd.DataFrame(
        {'Close': [100.0 + i for i in range(30)]},
        index=pd.DatetimeIndex(dates_15m)
    )
    
    dates_1d = [datetime(2026, 6, 26) - timedelta(days=i) for i in range(50)]
    dates_1d.reverse()
    df_1d = pd.DataFrame(
        {'High': [102.0 for _ in range(50)], 'Low': [98.0 for _ in range(50)], 'Close': [100.0 for _ in range(50)]},
        index=pd.DatetimeIndex(dates_1d)
    )
    
    def download_side_effect(*args, **kwargs):
        interval = kwargs.get('interval', '1d')
        if interval == '15m':
            return df_15m
        return df_1d
        
    mock_download.side_effect = download_side_effect
    
    target_time = datetime(2026, 6, 26, 12, 0, 0, tzinfo=timezone.utc)
    
    asyncio.run(backfill_history.run_historical_technical_analysis("tx_hist_ta", "XYZ", target_time))
    
    # Check DB
    conn = sqlite3.connect(pipeline.DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT rsi_14, atr FROM technical_signals WHERE transaction_id = 'tx_hist_ta'")
    row = cursor.fetchone()
    conn.close()
    
    assert row is not None
    assert 0.0 <= row[0] <= 100.0 # Valid RSI
    assert row[1] > 0.0 # Valid ATR
