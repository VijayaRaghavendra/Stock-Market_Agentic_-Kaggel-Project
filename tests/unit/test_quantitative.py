import os
import sqlite3
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pipeline

# Use a test database for all unit tests
@pytest.fixture(autouse=True)
def use_test_db(tmp_path, monkeypatch):
    test_db = os.path.join(tmp_path, "test_sentiment.db")
    monkeypatch.setattr(pipeline, "DB_NAME", test_db)
    # Also initialize the tables
    pipeline.init_dbs()
    yield test_db

def test_calculate_rsi_short_series():
    # If len(series) < 15, should return 50.0
    series = pd.Series([10.0, 11.0, 12.0])
    result = pipeline.calculate_rsi(series, period=14)
    assert result == 50.0

def test_calculate_rsi_valid():
    # Construct a series of length 20
    # Alternating prices to test gain/loss calculations
    prices = [10.0 + (i % 2) * 2 for i in range(20)]
    series = pd.Series(prices)
    result = pipeline.calculate_rsi(series, period=14)
    assert 0.0 <= result <= 100.0
    assert result != 50.0

def test_calculate_ema_short_series():
    series = pd.Series([10.0, 12.0])
    result = pipeline.calculate_ema(series, span=5)
    assert result == 12.0

def test_calculate_ema_valid():
    series = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])
    result = pipeline.calculate_ema(series, span=3)
    # Manual verification: EMA calculations are standard
    assert 10.0 < result <= 14.0

def test_calculate_atr_short_df():
    df = pd.DataFrame({
        'High': [10.0], 'Low': [8.0], 'Close': [9.0]
    })
    result = pipeline.calculate_atr(df, period=14)
    assert result == 0.0

def test_calculate_atr_valid():
    df = pd.DataFrame({
        'High': [10.0 + i for i in range(20)],
        'Low': [8.0 + i for i in range(20)],
        'Close': [9.0 + i for i in range(20)]
    })
    result = pipeline.calculate_atr(df, period=14)
    assert result > 0.0

@patch("yfinance.Ticker")
def test_run_fundamental_analysis_error_fallback(mock_ticker):
    # Set ticker info to empty/None to trigger fallback
    mock_ticker.return_value.info = None
    
    score = pipeline.run_fundamental_analysis("FAILTICKER")
    # Should safely return default score 50 instead of throwing error
    assert score == 50
    
    # Check if entry is saved in DB
    conn = sqlite3.connect(pipeline.DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT health_score FROM company_fundamentals WHERE ticker = ?", ("FAILTICKER",))
    row = cursor.fetchone()
    assert row is not None
    assert row[0] == 50
    conn.close()

@patch("yfinance.Ticker")
def test_run_fundamental_analysis_success(mock_ticker):
    # Mock ticker info structure
    mock_ticker.return_value.info = {
        "debtToEquity": 30.0, # max 20 pts (<=50 -> 20 pts)
        "grossMargins": 0.60, # max 20 pts (>=0.5 -> 20 pts)
        "profitMargins": 0.20, # max 20 pts (>=0.15 -> 20 pts)
        "revenueGrowth": 0.25, # max 20 pts (>=0.2 -> 20 pts)
        "freeCashflow": 1000000 # max 20 pts (>0 -> 20 pts)
    }
    
    score = pipeline.run_fundamental_analysis("GOODTICKER")
    # All criteria match maximum bounds, total should be 100
    assert score == 100
    
    # Check if entry is cached
    conn = sqlite3.connect(pipeline.DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT health_score, debt_to_equity, gross_margin FROM company_fundamentals WHERE ticker = ?", ("GOODTICKER",))
    row = cursor.fetchone()
    assert row is not None
    assert row[0] == 100
    assert row[1] == 30.0
    assert row[2] == 0.60
    conn.close()

@patch("yfinance.download")
def test_fetch_historical_price_at_success(mock_download):
    # Setup mock dataframe representing intraday bars
    times = [
        datetime(2026, 6, 26, 12, 0, 0),
        datetime(2026, 6, 26, 12, 5, 0),
        datetime(2026, 6, 26, 12, 10, 0),
    ]
    df = pd.DataFrame(
        {'Close': [100.0, 101.5, 102.0]},
        index=pd.DatetimeIndex(times)
    )
    mock_download.return_value = df
    
    # Request price close to 12:05
    target = datetime(2026, 6, 26, 12, 6, 0, tzinfo=timezone.utc)
    price = pipeline.fetch_historical_price_at("XYZ", target)
    
    assert price == 101.5

@patch("yfinance.download")
def test_fetch_historical_price_at_daily_fallback(mock_download):
    # Setup mock download to return empty df for intraday download,
    # and a daily close df for the fallback daily download.
    def mock_download_side_effect(ticker, *args, **kwargs):
        if kwargs.get('interval') in ['1m', '5m', '1h']:
            return pd.DataFrame()  # Empty intraday
        # Fallback daily close
        return pd.DataFrame(
            {'Close': [250.0]},
            index=pd.DatetimeIndex([datetime(2026, 6, 26)])
        )
    mock_download.side_effect = mock_download_side_effect
    
    target = datetime(2026, 6, 26, 12, 0, 0, tzinfo=timezone.utc)
    price = pipeline.fetch_historical_price_at("XYZ", target)
    
    assert price == 250.0

@patch("pipeline.fetch_historical_price_at")
def test_update_pending_price_outcomes(mock_fetch):
    # Setup fetch_historical_price_at to return specific mock prices
    # based on requested target_time offsets
    def fetch_price_side_effect(ticker, target_time):
        if target_time.tzinfo is not None:
            target_time = target_time.astimezone(timezone.utc).replace(tzinfo=None)
        entry_time = datetime(2026, 6, 26, 10, 0, 0)
        diff = target_time - entry_time
        if diff == timedelta(minutes=15):
            return 101.0
        elif diff == timedelta(hours=1):
            return 102.0
        elif diff == timedelta(days=1):
            return 105.0
        elif diff == timedelta(days=5):
            return 110.0
        return None
        
    mock_fetch.side_effect = fetch_price_side_effect
    
    # 1. Insert a pending record in trade_outcomes
    # Entry timestamp is set to a past time so all +15m, +1h, +1d, +5d intervals have elapsed
    entry_time = datetime(2026, 6, 26, 10, 0, 0, tzinfo=timezone.utc)
    
    conn = sqlite3.connect(pipeline.DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO trade_outcomes (
        transaction_id, ticker, entry_timestamp, entry_price, last_updated
    ) VALUES (?, ?, ?, ?, ?)
    """, ("test_tx_1", "ABC", entry_time.isoformat(), 100.0, datetime.now(timezone.utc).isoformat()))
    conn.commit()
    conn.close()
    
    # 2. Run update_pending_price_outcomes
    # Need to patch datetime.now to be in the future (e.g. 6 days after entry_time)
    future_now = entry_time + timedelta(days=6)
    
    with patch("pipeline.datetime") as mock_datetime:
        # Mock datetime.now(timezone.utc) and datetime.now()
        mock_datetime.now.return_value = future_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        
        pipeline.update_pending_price_outcomes()
        
    # 3. Verify outcomes table
    conn = sqlite3.connect(pipeline.DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
    SELECT price_15m, pct_change_15m, price_1h, pct_change_1h, price_1d, pct_change_1d, price_5d, pct_change_5d 
    FROM trade_outcomes WHERE transaction_id = 'test_tx_1'
    """)
    row = cursor.fetchone()
    conn.close()
    
    assert row is not None
    assert row[0] == 101.0   # price_15m
    assert row[1] == 1.0     # pct_change_15m
    assert row[2] == 102.0   # price_1h
    assert row[3] == 2.0     # pct_change_1h
    assert row[4] == 105.0   # price_1d
    assert row[5] == 5.0     # pct_change_1d
    assert row[6] == 110.0   # price_5d
    assert row[7] == 10.0    # pct_change_5d
