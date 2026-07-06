import os
import sqlite3
import pytest
import pickle
import pandas as pd
from unittest.mock import patch

import predict_pre_market
import train_model
import pipeline

@pytest.fixture
def mock_db_and_model(tmp_path, monkeypatch):
    """Fixture to set up test DB, populate records, train a model, and monkeypatch paths."""
    db_path = os.path.join(tmp_path, "test_sentiment.db")
    model_file = os.path.join(tmp_path, "test_model.pkl")
    
    # Initialize DB Schema using pipeline
    monkeypatch.setattr(pipeline, "DB_NAME", db_path)
    pipeline.init_dbs()
    
    # Insert 15 mock records to train a real model (not fallback)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    for i in range(15):
        tx_id = f"tx_{i}"
        ticker = f"TCK_{i}"
        # Populate tables
        cursor.execute("""
        INSERT INTO sentiment_reports (
            transaction_id, ticker, company_name, discovered_timestamp, article_timestamp, 
            source_domain, url, headline, catalyst_type, sentiment_score, credibility_score, impact_magnitude, impact_horizon
        ) VALUES (?, ?, 'Mock Company', '2026-06-26T12:00:00Z', '2026-06-26T11:00:00Z', 'yahoo.com', 'http://url', 'Headline', 'earnings', ?, 85, 'medium', 'swing')
        """, (tx_id, ticker, 0.1 * i))
        
        cursor.execute("""
        INSERT INTO technical_signals (transaction_id, ticker, timestamp, rsi_14, ema_20, ema_50, ema_200, atr) 
        VALUES (?, ?, '2026-06-26T12:00:00Z', 50.0, 10.0, 10.0, 10.0, 2.0)
        """, (tx_id, ticker))
        
        cursor.execute("""
        INSERT OR REPLACE INTO company_fundamentals (
            ticker, debt_to_equity, gross_margin, profit_margin, revenue_growth, free_cashflow, health_score, last_updated,
            held_percent_institutions, short_percent_of_float
        ) VALUES (?, 50.0, 0.4, 0.1, 0.1, 1000.0, 75, '2026-06-26T12:00:00Z', 0.78, 0.05)
        """, (ticker,))
        
        cursor.execute("""
        INSERT INTO trade_outcomes (
            transaction_id, ticker, entry_timestamp, entry_price, price_15m, pct_change_15m, price_1h, pct_change_1h, price_1d, pct_change_1d, price_5d, pct_change_5d, last_updated
        ) VALUES (?, ?, '2026-06-26T12:00:00Z', 100.0, 100.0, 0.0, 100.0, 0.0, ?, ?, 100.0, 0.0, '2026-06-26T12:00:00Z')
        """, (tx_id, ticker, 100.0 + i, 1.0 * i))
        
        cursor.execute("""
        INSERT INTO market_regime (transaction_id, timestamp, spy_above_ema200, vix_high)
        VALUES (?, '2026-06-26T12:00:00Z', 1, 0)
        """, (tx_id,))
        
    conn.commit()
    conn.close()
    
    # Monkeypatch paths in train_model and predict_pre_market
    monkeypatch.setattr(train_model, "DB_NAME", db_path)
    monkeypatch.setattr(train_model, "MODEL_PATH", model_file)
    monkeypatch.setattr(predict_pre_market, "DB_NAME", db_path)
    monkeypatch.setattr(predict_pre_market, "MODEL_PATH", model_file)
    
    # Train the model to generate the pickle file
    train_model.run_training()
    
    return db_path, model_file

def test_load_predictor_model_error_if_missing(tmp_path, monkeypatch):
    missing_file = os.path.join(tmp_path, "missing_model.pkl")
    monkeypatch.setattr(predict_pre_market, "MODEL_PATH", missing_file)
    
    with pytest.raises(FileNotFoundError):
        predict_pre_market.load_predictor_model()

def test_fetch_prediction_candidates_new_only(mock_db_and_model):
    db_path, _ = mock_db_and_model
    
    # Verify we fetch 15 candidates initially (none have predictions)
    df = predict_pre_market.fetch_prediction_candidates(db_path)
    assert len(df) == 15
    
    # Add a mock prediction for one tx
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO predictions VALUES ('tx_0', 'TCK_0', '2026-06-26', 1.5, 101.5, 98.0)")
    conn.commit()
    conn.close()
    
    # Now it should fetch 14 candidates (tx_0 filtered out)
    df = predict_pre_market.fetch_prediction_candidates(db_path)
    assert len(df) == 14

def test_align_live_features(mock_db_and_model):
    db_path, model_file = mock_db_and_model
    _, metadata = predict_pre_market.load_predictor_model()
    
    # Fetch a candidate
    df = predict_pre_market.fetch_prediction_candidates(db_path)
    row = df.iloc[0]
    
    # Align features
    df_aligned = predict_pre_market.align_live_features(row, metadata)
    
    # Assert features are correctly ordered and valued
    assert list(df_aligned.columns) == metadata["features_list"]
    assert df_aligned["sentiment_score"].iloc[0] == float(row["sentiment_score"])
    assert df_aligned["magnitude_encoded"].iloc[0] == 2.0  # 'medium'
    assert df_aligned["horizon_encoded"].iloc[0] == 2.0  # 'swing'
    # ATR is 2.0, entry is 100.0 -> normalized_atr = 0.02
    assert df_aligned["normalized_atr"].iloc[0] == 0.02
    assert df_aligned["health_score"].iloc[0] == 75.0
    # catalyst is 'earnings' -> cat_earnings dummy should be 1.0
    assert df_aligned["cat_earnings"].iloc[0] == 1.0

def test_generate_predictions_report_integration(mock_db_and_model):
    db_path, _ = mock_db_and_model
    
    # Run the predictions report generator
    results = predict_pre_market.generate_predictions_report(db_path, predict_all=True)
    
    # Assert all 15 records got scored and predicted
    assert len(results) == 15
    
    # Verify predictions table was written
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM predictions")
    count = cursor.fetchone()[0]
    conn.close()
    
    assert count == 15
    
    # Check structure of a result entry
    res = results[0]
    assert "ticker" in res
    assert "predicted_yield" in res
    assert "target_price" in res
    assert "stop_loss" in res
    assert res["target_price"] > 0
    assert res["stop_loss"] > 0
    # Since ATR is 2.0, entry is 100.0, stop loss is entry - 1.5 * atr = 97.0
    assert res["stop_loss"] == 97.0
