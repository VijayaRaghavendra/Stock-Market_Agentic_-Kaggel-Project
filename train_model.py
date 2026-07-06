import sqlite3
import pandas as pd
import numpy as np
import pickle
import os
import logging
from typing import Dict, Any, Tuple
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.base import clone

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("ModelTrainer")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(SCRIPT_DIR, "sentiment.db")
MODEL_PATH = os.path.join(SCRIPT_DIR, "model.pkl")

import yfinance as yf
from datetime import timedelta

# Mapping configurations for ordinal columns
MAGNITUDE_MAP = {"low": 1.0, "medium": 2.0, "high": 3.0}
HORIZON_MAP = {"intraday": 1.0, "swing": 2.0, "long-term": 3.0}

SECTOR_MAP = {
    'AAPL': 'tech', 'NVDA': 'tech', 'MSFT': 'tech', 'AMD': 'tech', 'PLTR': 'tech', 'HPE': 'tech', 'ORCL': 'tech', 'SMCI': 'tech', 'AVGO': 'tech', 'GWRE': 'tech', 'ZETA': 'tech',
    'TSLA': 'auto_ev', 'LCID': 'auto_ev', 'NIO': 'auto_ev', 'BFLY': 'auto_ev',
    'MRNA': 'biotech', 'SLS': 'biotech', 'IBRX': 'biotech', 'ABCL': 'biotech',
    'COIN': 'crypto', 'HOOD': 'crypto', 'RIOT': 'crypto', 'MARA': 'crypto',
    'BABA': 'consumer', 'DKNG': 'consumer', 'FDS': 'consumer', 'V': 'consumer',
    'ADEA': 'other', 'SRFM': 'other', 'BNDS': 'other', 'AXON': 'other', 'TSMC': 'tech', 'SOFI': 'finance'
}

def load_data_from_db(db_path: str = None, target_col: str = "pct_change_1d") -> pd.DataFrame:
    """Load and join the features from all database tables."""
    if db_path is None:
        db_path = DB_NAME
    if not os.path.exists(db_path):
        logger.warning(f"Database {db_path} does not exist.")
        return pd.DataFrame()
        
    conn = sqlite3.connect(db_path)
    # Join sentiment_reports, technical_signals, company_fundamentals, and trade_outcomes
    query = f"""
    SELECT 
        s.transaction_id,
        s.ticker,
        s.sentiment_score,
        s.impact_magnitude,
        s.impact_horizon,
        s.credibility_score,
        s.catalyst_type,
        s.surprise_score,
        t.rsi_14,
        t.atr,
        f.health_score,
        f.held_percent_institutions,
        f.short_percent_of_float,
        m.spy_above_ema200,
        m.vix_high,
        o.entry_timestamp,
        o.entry_price,
        o.{target_col} as target
    FROM sentiment_reports s
    LEFT JOIN technical_signals t ON s.transaction_id = t.transaction_id
    LEFT JOIN company_fundamentals f ON s.ticker = f.ticker
    LEFT JOIN market_regime m ON s.transaction_id = m.transaction_id
    LEFT JOIN trade_outcomes o ON s.transaction_id = o.transaction_id
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_spy_returns_for_dates(dates: pd.Series) -> pd.Series:
    """Download SPY daily close history and map to get SPY's daily returns for each trade entry date."""
    try:
        # Filter dates that are not null
        valid_dates = pd.to_datetime(dates.dropna(), format='ISO8601', utc=True)
        if valid_dates.empty:
            return pd.Series(0.0, index=dates.index)
            
        min_date = (valid_dates.min() - timedelta(days=5)).strftime("%Y-%m-%d")
        max_date = (valid_dates.max() + timedelta(days=5)).strftime("%Y-%m-%d")
        
        spy = yf.download("SPY", start=min_date, end=max_date, progress=False)
        if not spy.empty:
            close_col = spy['Close']
            if isinstance(close_col, pd.DataFrame):
                if 'SPY' in close_col.columns:
                    close_col = close_col['SPY']
                else:
                    close_col = close_col.iloc[:, 0]
            spy_returns = close_col.pct_change() * 100
            # Ensure index is timezone naive
            if spy_returns.index.tz is not None:
                spy_returns.index = spy_returns.index.tz_localize(None)
            
            mapped_returns = []
            for dt in dates:
                if pd.isna(dt):
                    mapped_returns.append(0.0)
                    continue
                dt_naive = pd.to_datetime(dt, format='ISO8601', utc=True).tz_convert(None).normalize()
                # Find closest trading day in spy_returns
                if dt_naive in spy_returns.index:
                    mapped_returns.append(float(spy_returns.loc[dt_naive]))
                else:
                    # Find closest preceding date
                    diffs = spy_returns.index - dt_naive
                    neg_diffs = diffs[diffs <= timedelta(0)]
                    if not neg_diffs.empty:
                        closest_date = neg_diffs.max() + dt_naive
                        mapped_returns.append(float(spy_returns.loc[closest_date]))
                    else:
                        mapped_returns.append(0.0)
            return pd.Series(mapped_returns, index=dates.index)
    except Exception as e:
        logger.warning(f"Failed to fetch SPY returns for excess return target: {e}")
    return pd.Series(0.0, index=dates.index)


def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Clean, encode, impute, and prepare the dataset for training."""
    if df.empty:
        raise ValueError("Cannot preprocess an empty DataFrame.")
        
    # Drop rows where target is missing
    df = df.dropna(subset=['target']).copy()
    if len(df) == 0:
        raise ValueError("No records found with valid target labels (all target values are NULL).")
        
    # Calculate excess S&P return (Commented out to predict raw returns for absolute day trading objective)
    y = df['target']
    # spy_ret = get_spy_returns_for_dates(df['entry_timestamp'])
    # y = y - spy_ret
    
    # 1. Map Ordinal Columns
    df['magnitude_encoded'] = df['impact_magnitude'].str.lower().map(MAGNITUDE_MAP).fillna(2.0)
    df['horizon_encoded'] = df['impact_horizon'].str.lower().map(HORIZON_MAP).fillna(2.0)
    
    # 2. Normalize ATR relative to Entry Price (volatility %)
    df['entry_price'] = df['entry_price'].fillna(0.0)
    df['normalized_atr'] = np.where(
        df['entry_price'] > 0,
        df['atr'] / df['entry_price'],
        0.0
    )
    
    # 3. Handle categorical: catalyst_type using one-hot encoding (Disabled to prevent sparse overfitting)
    # df['catalyst_type'] = df['catalyst_type'].fillna('unknown').str.lower()
    # catalyst_dummies = pd.get_dummies(df['catalyst_type'], prefix='cat')
    catalyst_categories = []
    
    # 4. Sector categorical mapping and encoding
    df['sector'] = df['ticker'].map(SECTOR_MAP).fillna('other').str.lower()
    sector_dummies = pd.get_dummies(df['sector'], prefix='sec')
    sector_categories = list(df['sector'].unique())
    
    # 5. Interaction Features
    df['sentiment_score'] = df['sentiment_score'].fillna(0.0)
    df['rsi_14'] = df['rsi_14'].fillna(50.0)
    df['surprise_score'] = df['surprise_score'].fillna(3.0)
    
    df['sentiment_x_magnitude'] = df['sentiment_score'] * df['magnitude_encoded']
    df['rsi_oversold'] = np.where(df['rsi_14'] < 40, 1.0, 0.0)
    df['rsi_oversold_x_sentiment'] = df['rsi_oversold'] * df['sentiment_score']

    # Keep numeric features
    numeric_cols = [
        'sentiment_score',
        'credibility_score',
        'magnitude_encoded',
        'horizon_encoded',
        'rsi_14',
        'normalized_atr',
        'health_score',
        'held_percent_institutions',
        'short_percent_of_float',
        'spy_above_ema200',
        'vix_high',
        'sentiment_x_magnitude',
        'rsi_oversold',
        'rsi_oversold_x_sentiment',
        'surprise_score'
    ]
    
    # Build final feature matrix
    X = df[numeric_cols].copy()
    X = pd.concat([X, sector_dummies], axis=1)
    
    # Compute medians for imputation
    feature_medians = {}
    for col in numeric_cols:
        median_val = X[col].median()
        if pd.isna(median_val):
            if col == 'sentiment_score': median_val = 0.0
            elif col == 'credibility_score': median_val = 50.0
            elif col == 'rsi_14': median_val = 50.0
            elif col == 'normalized_atr': median_val = 0.02
            elif col == 'health_score': median_val = 50.0
            elif col == 'held_percent_institutions': median_val = 0.60
            elif col == 'short_percent_of_float': median_val = 0.02
            elif col == 'spy_above_ema200': median_val = 1.0
            elif col == 'vix_high': median_val = 0.0
            elif col == 'surprise_score': median_val = 3.0
            else: median_val = 0.0
        feature_medians[col] = float(median_val)
        X[col] = X[col].fillna(median_val)
        
    # Convert dummy columns to floats (0.0 or 1.0) and fill NaNs with 0
    for col in X.columns:
        if col not in numeric_cols:
            X[col] = X[col].astype(float).fillna(0.0)
            
    # Save metadata for model loading
    metadata = {
        "feature_medians": feature_medians,
        "catalyst_categories": catalyst_categories,
        "sector_categories": sector_categories,
        "features_list": list(X.columns),
        "numeric_features": numeric_cols
    }
    
    return X, y, metadata

def train_model_pipeline(db_path: str = None, target_col: str = "pct_change_1h") -> Tuple[Any, Dict[str, Any]]:
    """Load data, preprocess, train the best model, and return it along with metadata."""
    if db_path is None:
        db_path = DB_NAME
    logger.info(f"Loading data from {db_path} targeting '{target_col}'...")
    df = load_data_from_db(db_path, target_col)
    
    if df.empty or len(df.dropna(subset=['target'])) == 0:
        logger.warning("No labeled training data found in database. Building fallback dummy model.")
        return build_fallback_dummy_model(target_col)
        
    try:
        # Sort temporally to preserve time order for TimeSeriesSplit
        df = df.dropna(subset=['target']).copy()
        df['entry_timestamp'] = pd.to_datetime(df['entry_timestamp'], format='ISO8601', utc=True)
        df = df.sort_values(by='entry_timestamp').reset_index(drop=True)
        
        X, y, metadata = preprocess_data(df)
        num_samples = len(X)
        logger.info(f"Loaded {num_samples} training samples.")
        
        # Decide model based on data size to prevent overfitting
        if num_samples < 10:
            logger.info("Dataset too small (<10 samples). Training Linear Regression fallback model.")
            model = LinearRegression()
            model.fit(X, y)
        else:
            logger.info("Training models with TimeSeriesSplit and GridSearchCV hyperparameter tuning.")
            cv_splits = 5 if num_samples >= 25 else 3
            tscv = TimeSeriesSplit(n_splits=cv_splits)
            
            # Grid Search for Random Forest (regularized hyperparams to prevent overfitting)
            rf = RandomForestRegressor(random_state=42)
            rf_grid = {
                'n_estimators': [50, 100, 150],
                'max_depth': [3, 4, 5],
                'min_samples_split': [5, 10]
            }
            rf_search = GridSearchCV(
                estimator=rf,
                param_grid=rf_grid,
                cv=tscv,
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            rf_search.fit(X, y)
            rf_model = rf_search.best_estimator_
            rf_score = rf_search.best_score_
            
            # Grid Search for Gradient Boosting (regularized hyperparams to prevent overfitting)
            gb = GradientBoostingRegressor(random_state=42)
            gb_grid = {
                'n_estimators': [50, 100, 150],
                'max_depth': [3, 4, 5],
                'learning_rate': [0.01, 0.05, 0.1]
            }
            gb_search = GridSearchCV(
                estimator=gb,
                param_grid=gb_grid,
                cv=tscv,
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            gb_search.fit(X, y)
            gb_model = gb_search.best_estimator_
            gb_score = gb_search.best_score_
            
            # Compare and select best model
            if gb_score > rf_score:
                candidate_model = gb_model
                logger.info(f"Candidate Selected: Gradient Boosting Regressor. Best Parameters: {gb_search.best_params_}")
            else:
                candidate_model = rf_model
                logger.info(f"Candidate Selected: Random Forest Regressor. Best Parameters: {rf_search.best_params_}")
                
            # Compute Train vs. Validation (Out-of-Sample) performance across splits to monitor overfitting
            train_mses, val_mses = [], []
            train_r2s, val_r2s = [], []
            
            for train_idx, val_idx in tscv.split(X):
                X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                
                fold_model = clone(candidate_model)
                fold_model.fit(X_tr, y_tr)
                
                pred_tr = fold_model.predict(X_tr)
                pred_val = fold_model.predict(X_val)
                
                train_mses.append(mean_squared_error(y_tr, pred_tr))
                val_mses.append(mean_squared_error(y_val, pred_val))
                train_r2s.append(r2_score(y_tr, pred_tr))
                val_r2s.append(r2_score(y_val, pred_val))
                
            mean_train_mse = np.mean(train_mses)
            mean_val_mse = np.mean(val_mses)
            mean_train_r2 = np.mean(train_r2s)
            mean_val_r2 = np.mean(val_r2s)
            
            logger.info("=== TimeSeriesSplit Out-of-Sample Performance ===")
            logger.info(f"  Train MSE: {mean_train_mse:.4f} | Validation MSE: {mean_val_mse:.4f}")
            logger.info(f"  Train R2:  {mean_train_r2:.4f}  | Validation R2:  {mean_val_r2:.4f}")
            logger.info("=================================================")
            
            # Run Ridge CV to compare validation MSE
            ridge_cv = GridSearchCV(
                estimator=Ridge(),
                param_grid={'alpha': [1.0, 10.0, 50.0, 100.0, 200.0, 500.0]},
                cv=tscv,
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            ridge_cv.fit(X, y)
            ridge_best_mse = -ridge_cv.best_score_
            
            # Fallback guard: only discard the tree candidate if its validation MSE is worse than the Ridge regressor's MSE
            if mean_val_mse > ridge_best_mse:
                logger.warning(f"WARNING: Tree candidate validation MSE ({mean_val_mse:.4f}) is worse than Ridge baseline MSE ({ridge_best_mse:.4f}).")
                logger.warning("Discarding tree candidate in favor of regularized Ridge model.")
                model = ridge_cv.best_estimator_
                
                # Re-calculate CV metrics for Ridge
                train_mses, val_mses = [], []
                train_r2s, val_r2s = [], []
                for train_idx, val_idx in tscv.split(X):
                    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    fold_model = clone(model)
                    fold_model.fit(X_tr, y_tr)
                    
                    pred_tr = fold_model.predict(X_tr)
                    pred_val = fold_model.predict(X_val)
                    
                    train_mses.append(mean_squared_error(y_tr, pred_tr))
                    val_mses.append(mean_squared_error(y_val, pred_val))
                    train_r2s.append(r2_score(y_tr, pred_tr))
                    val_r2s.append(r2_score(y_val, pred_val))
                
                mean_train_mse = np.mean(train_mses)
                mean_val_mse = np.mean(val_mses)
                mean_train_r2 = np.mean(train_r2s)
                mean_val_r2 = np.mean(val_r2s)
                logger.info("=== Ridge Fallback CV Performance ===")
                logger.info(f"  Train MSE: {mean_train_mse:.4f} | Validation MSE: {mean_val_mse:.4f}")
                logger.info(f"  Train R2:  {mean_train_r2:.4f}  | Validation R2:  {mean_val_r2:.4f}")
                logger.info("=====================================")
            else:
                logger.info(f"Tree candidate validation MSE ({mean_val_mse:.4f}) is superior to Ridge baseline MSE ({ridge_best_mse:.4f}). Keeping tree model.")
                model = candidate_model
            
            # Fit final model on full dataset
            model.fit(X, y)
                
        # Evaluate model performance on full set
        predictions = model.predict(X)
        mse = mean_squared_error(y, predictions)
        r2 = r2_score(y, predictions)
        
        logger.info(f"Full-set Training evaluation: MSE={mse:.4f}, R2={r2:.4f}")
        metadata['metrics'] = {
            "mse": float(mse), 
            "r2": float(r2),
            "cv_val_mse": float(mean_val_mse) if 'mean_val_mse' in locals() else float(mse),
            "cv_val_r2": float(mean_val_r2) if 'mean_val_r2' in locals() else float(r2)
        }
        metadata['fallback'] = False
        
        return model, metadata
        
    except Exception as e:
        logger.error(f"Error during training pipeline: {e}", exc_info=True)
        return build_fallback_dummy_model(target_col)

class DummyRegressor:
    def fit(self, X, y): pass
    def predict(self, X):
        return np.zeros(len(X))

def build_fallback_dummy_model(target_col: str) -> Tuple[Any, Dict[str, Any]]:
    """Build a dummy model that predicts the historical average or 0.0 when no data is available."""
    logger.info("Building fallback model predicting 0.0...")
    model = DummyRegressor()
    metadata = {
        "feature_medians": {
            'sentiment_score': 0.0,
            'credibility_score': 50.0,
            'magnitude_encoded': 2.0,
            'horizon_encoded': 2.0,
            'rsi_14': 50.0,
            'normalized_atr': 0.02,
            'health_score': 50.0,
            'held_percent_institutions': 0.60,
            'short_percent_of_float': 0.02,
            'spy_above_ema200': 1.0,
            'vix_high': 0.0
        },
        "catalyst_categories": [],
        "features_list": [
            'sentiment_score', 'credibility_score', 'magnitude_encoded', 'horizon_encoded', 'rsi_14', 'normalized_atr', 'health_score',
            'held_percent_institutions', 'short_percent_of_float', 'spy_above_ema200', 'vix_high'
        ],
        "numeric_features": [
            'sentiment_score', 'credibility_score', 'magnitude_encoded', 'horizon_encoded', 'rsi_14', 'normalized_atr', 'health_score',
            'held_percent_institutions', 'short_percent_of_float', 'spy_above_ema200', 'vix_high'
        ],
        "metrics": {"mse": 0.0, "r2": 0.0},
        "fallback": True
    }
    return model, metadata

def run_training():
    """Main function to run training and save the model file."""
    model, metadata = train_model_pipeline()
    
    # Save the model and metadata
    payload = {
        "model": model,
        "metadata": metadata
    }
    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(payload, f)
        
    logger.info(f"Model and metadata successfully saved to {MODEL_PATH}")
    if metadata.get('fallback'):
        logger.info("Note: Trained model is a FALLBACK model because there was insufficient training data.")

if __name__ == "__main__":
    run_training()
