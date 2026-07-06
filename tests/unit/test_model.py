import os
import sqlite3
import pytest
import pickle
import pandas as pd
from datetime import datetime, timezone
from unittest.mock import patch

import train_model
import pipeline

@pytest.fixture
def test_db_setup(tmp_path, monkeypatch):
    """Fixture to set up a clean, structured SQLite DB in a temp directory."""
    db_path = os.path.join(tmp_path, "test_sentiment.db")
    monkeypatch.setattr(pipeline, "DB_NAME", db_path)
    pipeline.init_dbs()
    return db_path

def add_mock_record(db_path, tx_id, ticker, sentiment, magnitude, horizon, rsi, atr, health, entry, pct_change):
    """Helper to insert a single synchronized mock record across all tables."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
    INSERT INTO sentiment_reports (
        transaction_id, ticker, sentiment_score, impact_magnitude, impact_horizon, credibility_score, catalyst_type
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (tx_id, ticker, sentiment, magnitude, horizon, 85, "earnings"))
    
    cursor.execute("""
    INSERT INTO technical_signals (transaction_id, ticker, rsi_14, atr) VALUES (?, ?, ?, ?)
    """, (tx_id, ticker, rsi, atr))
    
    cursor.execute("""
    INSERT OR REPLACE INTO company_fundamentals (
        ticker, health_score, held_percent_institutions, short_percent_of_float
    ) VALUES (?, ?, ?, ?)
    """, (ticker, health, 0.78, 0.05))
    
    cursor.execute("""
    INSERT INTO trade_outcomes (transaction_id, ticker, entry_price, pct_change_1d) VALUES (?, ?, ?, ?)
    """, (tx_id, ticker, entry, pct_change))
    
    cursor.execute("""
    INSERT INTO market_regime (transaction_id, spy_above_ema200, vix_high) VALUES (?, ?, ?)
    """, (tx_id, 1, 0))
    
    conn.commit()
    conn.close()

def test_load_data_empty_db(test_db_setup):
    df = train_model.load_data_from_db(test_db_setup)
    assert df.empty

def test_preprocessing_ordinal_mapping(test_db_setup):
    # Insert 1 record
    add_mock_record(
        test_db_setup, "tx_1", "AAPL",
        sentiment=0.8, magnitude="high", horizon="long-term",
        rsi=45.0, atr=5.0, health=85, entry=100.0, pct_change=3.5
    )
    
    df = train_model.load_data_from_db(test_db_setup)
    X, y, metadata = train_model.preprocess_data(df)
    
    assert len(X) == 1
    assert y.iloc[0] == 3.5
    
    # Verify ordinal maps: high -> 3.0, long-term -> 3.0
    assert X['magnitude_encoded'].iloc[0] == 3.0
    assert X['horizon_encoded'].iloc[0] == 3.0
    # Verify ATR normalization: 5.0 / 100.0 = 0.05
    assert X['normalized_atr'].iloc[0] == 0.05
    # Verify health score
    assert X['health_score'].iloc[0] == 85.0
    
    # Check catalyst dummy variables
    assert 'cat_earnings' in X.columns
    assert X['cat_earnings'].iloc[0] == 1.0

def test_training_pipeline_fallback(test_db_setup):
    # Empty DB should trigger fallback dummy model
    model, metadata = train_model.train_model_pipeline(test_db_setup)
    assert metadata['fallback'] is True
    
    # Test fallback prediction returns zeros
    X_dummy = pd.DataFrame([{'sentiment_score': 0.5, 'credibility_score': 80.0, 'magnitude_encoded': 2.0, 'horizon_encoded': 2.0, 'rsi_14': 50.0, 'normalized_atr': 0.02, 'health_score': 50.0}])
    preds = model.predict(X_dummy)
    assert preds[0] == 0.0

def test_training_pipeline_small_dataset_linear(test_db_setup):
    # Insert 5 records (less than 10, should use LinearRegression fallback)
    for i in range(5):
        add_mock_record(
            test_db_setup, f"tx_{i}", f"TICKER_{i}",
            sentiment=0.2 * i, magnitude="medium", horizon="swing",
            rsi=50.0, atr=2.0, health=60, entry=10.0, pct_change=1.5 * i
        )
        
    model, metadata = train_model.train_model_pipeline(test_db_setup)
    assert metadata['fallback'] is False
    assert metadata['metrics']['mse'] is not None
    # We should have used LinearRegression (check if coefficients exist)
    assert hasattr(model, 'coef_')

def test_training_pipeline_larger_dataset_random_forest(test_db_setup):
    # Insert 12 records (10+, should use RandomForestRegressor)
    for i in range(12):
        add_mock_record(
            test_db_setup, f"tx_{i}", f"TICKER_{i}",
            sentiment=0.1 * i, magnitude="medium", horizon="swing",
            rsi=40.0 + i, atr=1.0, health=70, entry=50.0, pct_change=0.5 * i
        )
        
    model, metadata = train_model.train_model_pipeline(test_db_setup)
    assert metadata['fallback'] is False
    # Verify RandomForestRegressor properties
    assert hasattr(model, 'estimators_')
    assert len(model.estimators_) == 50

def test_run_training_saves_file(test_db_setup, tmp_path, monkeypatch):
    # Mock database path and model export path in train_model module
    test_model_file = os.path.join(tmp_path, "test_model.pkl")
    monkeypatch.setattr(train_model, "DB_NAME", test_db_setup)
    monkeypatch.setattr(train_model, "MODEL_PATH", test_model_file)
    
    # Populate a mock record
    add_mock_record(
        test_db_setup, "tx_1", "MSFT",
        sentiment=0.5, magnitude="low", horizon="intraday",
        rsi=60.0, atr=3.0, health=90, entry=150.0, pct_change=1.2
    )
    
    # Execute training
    train_model.run_training()
    
    # Assert model file was created
    assert os.path.exists(test_model_file)
    
    # Load and verify pickle payload
    with open(test_model_file, "rb") as f:
        payload = pickle.load(f)
        
    assert "model" in payload
    assert "metadata" in payload
    assert payload["metadata"]["fallback"] is False
