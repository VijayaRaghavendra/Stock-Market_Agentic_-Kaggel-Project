import sqlite3
import pandas as pd
import numpy as np
import pickle
import os
import logging
from datetime import datetime, timezone
from typing import Dict, Any, Tuple, List
import pipeline
from train_model import SECTOR_MAP
import yfinance as yf

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("PredictorAgent")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(SCRIPT_DIR, "sentiment.db")
MODEL_PATH = os.path.join(SCRIPT_DIR, "model.pkl")

MAGNITUDE_MAP = {"low": 1.0, "medium": 2.0, "high": 3.0}
HORIZON_MAP = {"intraday": 1.0, "swing": 2.0, "long-term": 3.0}

class DummyRegressor:
    def fit(self, X, y): pass
    def predict(self, X):
        return np.zeros(len(X))

def load_predictor_model() -> Tuple[Any, Dict[str, Any]]:
    """Load the model and preprocessing metadata from model.pkl."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file {MODEL_PATH} not found. Please run the model trainer first: 'uv run python train_model.py'"
        )
        
    with open(MODEL_PATH, "rb") as f:
        payload = pickle.load(f)
        
    return payload["model"], payload["metadata"]

def fetch_prediction_candidates(db_path: str, predict_all: bool = False) -> pd.DataFrame:
    """Fetch candidates from database that have sentiment reports and technical/fundamental signals."""
    if not os.path.exists(db_path):
        logger.error(f"Database {db_path} does not exist.")
        return pd.DataFrame()
        
    conn = sqlite3.connect(db_path)
    
    # Filter clause: predict all records if predict_all is True.
    # Otherwise, include any news discovered in the last 24 hours OR records that have not been scored yet.
    if predict_all:
        filter_clause = ""
    else:
        from datetime import timedelta
        one_day_ago = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        filter_clause = f"WHERE s.discovered_timestamp >= '{one_day_ago}' OR s.transaction_id NOT IN (SELECT transaction_id FROM predictions)"
    
    query = f"""
    SELECT 
        s.transaction_id,
        s.ticker,
        s.company_name,
        s.discovered_timestamp,
        s.sentiment_score,
        s.impact_magnitude,
        s.impact_horizon,
        s.credibility_score,
        s.catalyst_type,
        s.headline,
        s.surprise_score,
        t.rsi_14,
        t.atr,
        f.health_score,
        f.held_percent_institutions,
        f.short_percent_of_float,
        m.spy_above_ema200,
        m.vix_high,
        o.entry_price
    FROM sentiment_reports s
    LEFT JOIN technical_signals t ON s.transaction_id = t.transaction_id
    LEFT JOIN company_fundamentals f ON s.ticker = f.ticker
    LEFT JOIN market_regime m ON s.transaction_id = m.transaction_id
    LEFT JOIN trade_outcomes o ON s.transaction_id = o.transaction_id
    {filter_clause}
    ORDER BY s.discovered_timestamp DESC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def align_live_features(row: pd.Series, metadata: Dict[str, Any]) -> pd.DataFrame:
    """Align live candidate features with the model's training columns."""
    features_list = metadata["features_list"]
    feature_medians = metadata["feature_medians"]
    
    # 1. Map Ordinal Columns
    magnitude_val = MAGNITUDE_MAP.get(str(row['impact_magnitude']).lower(), 2.0)
    horizon_val = HORIZON_MAP.get(str(row['impact_horizon']).lower(), 2.0)
    
    # 2. Normalize ATR
    entry_price = float(row['entry_price']) if pd.notna(row['entry_price']) and row['entry_price'] > 0 else 0.0
    atr = float(row['atr']) if pd.notna(row['atr']) else 0.0
    normalized_atr = atr / entry_price if entry_price > 0 else feature_medians.get('normalized_atr', 0.02)
    
    # Fill standard numeric inputs
    live_features = {
        'sentiment_score': float(row['sentiment_score']) if pd.notna(row['sentiment_score']) else feature_medians.get('sentiment_score', 0.0),
        'credibility_score': float(row['credibility_score']) if pd.notna(row['credibility_score']) else feature_medians.get('credibility_score', 50.0),
        'magnitude_encoded': magnitude_val,
        'horizon_encoded': horizon_val,
        'rsi_14': float(row['rsi_14']) if pd.notna(row['rsi_14']) else feature_medians.get('rsi_14', 50.0),
        'normalized_atr': normalized_atr,
        'health_score': float(row['health_score']) if pd.notna(row['health_score']) else feature_medians.get('health_score', 50.0),
        'held_percent_institutions': float(row.get('held_percent_institutions')) if pd.notna(row.get('held_percent_institutions')) else feature_medians.get('held_percent_institutions', 0.60),
        'short_percent_of_float': float(row.get('short_percent_of_float')) if pd.notna(row.get('short_percent_of_float')) else feature_medians.get('short_percent_of_float', 0.02),
        'spy_above_ema200': float(row.get('spy_above_ema200')) if pd.notna(row.get('spy_above_ema200')) else feature_medians.get('spy_above_ema200', 1.0),
        'vix_high': float(row.get('vix_high')) if pd.notna(row.get('vix_high')) else feature_medians.get('vix_high', 0.0),
        'surprise_score': float(row['surprise_score']) if pd.notna(row.get('surprise_score')) else feature_medians.get('surprise_score', 3.0)
    }
    
    # Calculate interaction features
    sentiment_val = live_features['sentiment_score']
    rsi_val = live_features['rsi_14']
    rsi_oversold_val = 1.0 if rsi_val < 40 else 0.0
    
    live_features['sentiment_x_magnitude'] = sentiment_val * magnitude_val
    live_features['rsi_oversold'] = rsi_oversold_val
    live_features['rsi_oversold_x_sentiment'] = rsi_oversold_val * sentiment_val
    
    # 3. Align categorical catalyst type one-hot encoding columns
    catalyst_type = str(row['catalyst_type']).lower() if pd.notna(row['catalyst_type']) else 'unknown'
    for col in features_list:
        if col.startswith('cat_'):
            cat_name = col[4:] # Extract category name after 'cat_'
            live_features[col] = 1.0 if catalyst_type == cat_name else 0.0
            
    # 4. Align categorical sector one-hot encoding columns
    sector_name = SECTOR_MAP.get(str(row['ticker']).upper(), 'other').lower()
    for col in features_list:
        if col.startswith('sec_'):
            sec_cat = col[4:] # Extract category name after 'sec_'
            live_features[col] = 1.0 if sector_name == sec_cat else 0.0
            
    # Construct single-row DataFrame with correct columns
    df_features = pd.DataFrame([live_features])
    
    # Ensure all expected columns exist, fill missing ones with 0.0 (new categories not seen in training)
    for col in features_list:
        if col not in df_features.columns:
            df_features[col] = 0.0
            
    # Order columns exactly as expected by model
    df_features = df_features[features_list]
    return df_features

def log_prediction_to_db(db_path: str, tx_id: str, ticker: str, yield_val: float, target_price: float, stop_loss: float):
    """Save prediction output into the predictions SQLite table."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    now_str = datetime.now(timezone.utc).isoformat()
    try:
        cursor.execute("""
        INSERT OR REPLACE INTO predictions (
            transaction_id, ticker, prediction_timestamp, predicted_yield, predicted_target_price, recommended_stop_loss
        ) VALUES (?, ?, ?, ?, ?, ?)
        """, (tx_id, ticker, now_str, yield_val, target_price, stop_loss))
        conn.commit()
    except Exception as e:
        logger.error(f"Failed to log prediction to database: {e}")
    finally:
        conn.close()

def generate_predictions_report(db_path: str = DB_NAME, predict_all: bool = False, full_headlines: bool = False, show_all: bool = False) -> List[Dict[str, Any]]:
    """Load model, score all eligible database records, rank them, and print prediction summary."""
    # Ensure database schema is fully initialized (creates predictions table if missing)
    old_db_name = pipeline.DB_NAME
    try:
        pipeline.DB_NAME = db_path
        pipeline.init_dbs()
    finally:
        pipeline.DB_NAME = old_db_name

    try:
        model, metadata = load_predictor_model()
    except Exception as me:
        logger.error(me)
        return []
        
    df_candidates = fetch_prediction_candidates(db_path, predict_all)
    
    if df_candidates.empty:
        # If no new records, try fetching the last 5 overall entries to demonstrate
        if not predict_all:
            logger.info("No new unpredicted candidates found. Fetching last 5 overall database entries for display demonstration.")
            df_candidates = fetch_prediction_candidates(db_path, predict_all=True).head(5)
            
    if df_candidates.empty:
        logger.warning("No records found in database to generate predictions for. Run pipeline.py first!")
        return []
        
    results = []
    
    for _, row in df_candidates.iterrows():
        try:
            # Prepare feature vector
            X_live = align_live_features(row, metadata)
            
            # Predict yield
            predicted_yield = float(model.predict(X_live)[0])
            
            # Extract basic price variables
            ticker = str(row['ticker'])
            entry_price = float(row['entry_price']) if pd.notna(row['entry_price']) and row['entry_price'] > 0 else 0.0
            
            # If entry price is missing, query yfinance dynamically to fetch current/last price
            if entry_price == 0.0:
                try:
                    logger.info(f"Entry price missing for {ticker} in database. Fetching live fallback price from yfinance...")
                    ticker_obj = yf.Ticker(ticker)
                    current_price = getattr(ticker_obj.fast_info, 'last_price', None)
                    if current_price is None or pd.isna(current_price) or current_price <= 0:
                        # Fallback to history
                        t_hist = ticker_obj.history(period="1d")
                        if not t_hist.empty:
                            close_col = t_hist['Close']
                            if close_col.ndim > 1:
                                close_col = close_col.iloc[:, 0]
                            current_price = float(close_col.iloc[-1])
                            
                    if current_price and current_price > 0:
                        entry_price = current_price
                        logger.info(f"Retrieved live entry price for {ticker} dynamically: ${entry_price:.2f}")
                        
                        # Save the updated entry price to the database under trade_outcomes
                        try:
                            conn_upd = sqlite3.connect(db_path)
                            cursor_upd = conn_upd.cursor()
                            cursor_upd.execute(
                                "UPDATE trade_outcomes SET entry_price = ?, last_updated = ? WHERE transaction_id = ?",
                                (entry_price, datetime.now(timezone.utc).isoformat(), row['transaction_id'])
                            )
                            if cursor_upd.rowcount == 0:
                                cursor_upd.execute(
                                    "INSERT OR REPLACE INTO trade_outcomes (transaction_id, ticker, entry_timestamp, entry_price, last_updated) VALUES (?, ?, ?, ?, ?)",
                                    (row['transaction_id'], ticker, row['discovered_timestamp'], entry_price, datetime.now(timezone.utc).isoformat())
                                )
                            conn_upd.commit()
                            conn_upd.close()
                        except Exception as dbe:
                            logger.warning(f"Failed to save dynamic entry price for {ticker} to DB: {dbe}")
                except Exception as pe:
                    logger.warning(f"Failed to fetch live price for {ticker} dynamically: {pe}")

            atr = float(row['atr']) if pd.notna(row['atr']) else 0.0
            
            # Calculate target price and stop-loss
            if entry_price > 0:
                target_price = entry_price * (1 + predicted_yield / 100)
                # Recommended stop loss: Entry - 1.5 * ATR (or 5% fallback)
                stop_loss = entry_price - (1.5 * atr) if atr > 0 else entry_price * 0.95
            else:
                target_price = 0.0
                stop_loss = 0.0
                
            # Log back to database
            log_prediction_to_db(
                db_path,
                str(row['transaction_id']),
                str(row['ticker']),
                predicted_yield,
                target_price,
                stop_loss
            )
            
            results.append({
                "ticker": row['ticker'],
                "headline": row['headline'],
                "sentiment": row['sentiment_score'],
                "rsi": row['rsi_14'],
                "health": row['health_score'],
                "entry": entry_price,
                "predicted_yield": predicted_yield,
                "target_price": target_price,
                "stop_loss": stop_loss,
                "fallback_mode": metadata.get('fallback', False)
            })
            
        except Exception as pe:
            logger.warning(f"Failed to generate prediction for ticker {row.get('ticker')}: {pe}")
            continue
            
    # Group results by ticker to avoid duplicate rows for the same stock
    grouped_results = {}
    for res in results:
        t = res['ticker']
        if t not in grouped_results:
            grouped_results[t] = []
        grouped_results[t].append(res)
        
    summarized_results = []
    for ticker, group in grouped_results.items():
        # Sort group by predicted_yield descending (highest conviction first)
        group = sorted(group, key=lambda x: x['predicted_yield'], reverse=True)
        primary = group[0]
        
        # Average sentiment of all articles in the group
        sentiments = [g['sentiment'] for g in group if g['sentiment'] is not None]
        avg_sentiment = float(np.mean(sentiments)) if sentiments else primary['sentiment']
        
        # Combine all unique headlines
        headlines = []
        for g in group:
            if g['headline'] not in headlines:
                headlines.append(g['headline'])
                
        summarized_results.append({
            "ticker": ticker,
            "predicted_yield": primary['predicted_yield'],
            "sentiment": avg_sentiment,
            "rsi": primary['rsi'],
            "health": primary['health'],
            "entry": primary['entry'],
            "target_price": primary['target_price'],
            "stop_loss": primary['stop_loss'],
            "headline": primary['headline'],
            "headlines": headlines,
            "fallback_mode": primary['fallback_mode']
        })
        
    # Rank summarized results by predicted yield (highest yield first)
    summarized_results = sorted(summarized_results, key=lambda x: x['predicted_yield'], reverse=True)
    
    # Filter for positive predicted yields to keep report actionable for user
    if show_all:
        display_results = summarized_results
        filtered_count = 0
    else:
        display_results = [r for r in summarized_results if r['predicted_yield'] > 0.0]
        filtered_count = len(summarized_results) - len(display_results)
        
    # Print beautiful report board
    print("\n" + "=" * 110)
    print(" " * 40 + "PRE-MARKET ML PREDICTOR REPORT")
    print("=" * 110)
    
    if not display_results:
        print(f"\n   [ Preserved Capital Mode ] No positive yield opportunities predicted today.")
        if filtered_count > 0:
            print(f"   (Filtered out {filtered_count} negative/neutral yield tickers running in background)\n")
    else:
        print(f"{'Rank':<4} | {'Ticker':<8} | {'Predict %':<9} | {'Sentiment':<9} | {'RSI':<5} | {'Health':<6} | {'Entry':<8} | {'Target':<8} | {'Stop Loss':<9} | {'Headline'}")
        print("-" * 110)
        
        for i, res in enumerate(display_results, 1):
            yield_str = f"{res['predicted_yield']:+.2f}%"
            sent_str = f"{res['sentiment']:+.2f}" if res['sentiment'] is not None else "N/A"
            rsi_str = f"{res['rsi']:.1f}" if pd.notna(res['rsi']) else "N/A"
            health_str = str(int(res['health'])) if pd.notna(res['health']) else "N/A"
            entry_str = f"${res['entry']:.2f}" if res['entry'] > 0 else "N/A"
            target_str = f"${res['target_price']:.2f}" if res['target_price'] > 0 else "N/A"
            stop_str = f"${res['stop_loss']:.2f}" if res['stop_loss'] > 0 else "N/A"
            
            # Show primary headline, append count if there are multiple news items
            news_count = len(res['headlines'])
            suffix = f" (+{news_count - 1} more)" if news_count > 1 else ""
            
            if full_headlines:
                short_headline = res['headline'] + suffix
            else:
                avail_len = 32 - len(suffix)
                base_headline = res['headline']
                if len(base_headline) > avail_len:
                    short_headline = base_headline[:avail_len - 3] + "..." + suffix
                else:
                    short_headline = base_headline + suffix
            
            print(f"#{i:<3} | {res['ticker']:<8} | {yield_str:<9} | {sent_str:<9} | {rsi_str:<5} | {health_str:<6} | {entry_str:<8} | {target_str:<8} | {stop_str:<9} | {short_headline}")
            
        print("=" * 110)
        if filtered_count > 0:
            print(f"   (Filtered out {filtered_count} negative/neutral yield tickers running in background)")
            
    if summarized_results and summarized_results[0]['fallback_mode']:
        print("NOTE: Model is currently running in FALLBACK Mode (predicting 0.0%) due to insufficient historical training data.")
        print("Run the pipeline daily to collect completed outcome records, then run 'uv run python train_model.py' to optimize.")
    print("=" * 110 + "\n")
    
    # Print detailed news list below the table (only for displayed positive results)
    if display_results:
        print("\n" + "=" * 110)
        print(" " * 42 + "DETAILED CATALYST HEADLINES")
        print("=" * 110)
        for res in display_results:
            print(f"\n🔹 {res['ticker']} (Avg Sentiment: {res['sentiment']:+.2f} | Predict: {res['predicted_yield']:+.2f}%)")
            for j, h in enumerate(res['headlines'], 1):
                print(f"  {j}. {h}")
        print("=" * 110 + "\n")
        
    return display_results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-headlines", action="store_true", help="Print full untruncated headlines")
    parser.add_argument("--predict-all", action="store_true", help="Predict for all records, not just new ones")
    parser.add_argument("--show-all", action="store_true", help="Include negative/neutral yield predictions in the report")
    args = parser.parse_args()
    generate_predictions_report(predict_all=args.predict_all, full_headlines=args.full_headlines, show_all=args.show_all)
