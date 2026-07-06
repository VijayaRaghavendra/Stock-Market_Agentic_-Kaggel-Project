import sqlite3
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(SCRIPT_DIR, "sentiment.db")
CACHE_DB_NAME = os.path.join(SCRIPT_DIR, "cache.db")

def print_separator(char="-", length=100):
    print(char * length)

def view_sentiment_reports():
    if not os.path.exists(DB_NAME):
        print(f"Database {DB_NAME} does not exist yet. Run the pipeline first!")
        return
        
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT transaction_id, ticker, company_name, sentiment_score, catalyst_type, impact_magnitude, impact_horizon, credibility_score, headline FROM sentiment_reports")
        rows = cursor.fetchall()
        
        print("\n=== SENTIMENT REPORTS ===")
        if not rows:
            print("No records found in sentiment_reports table.")
            return
            
        # Print headers
        print(f"{'Ticker':<8} | {'Company':<15} | {'Score':<6} | {'Magnitude':<10} | {'Horizon':<10} | {'Cred':<4} | {'Catalyst':<12} | {'Headline'}")
        print_separator()
        for row in rows:
            tx_id, ticker, company, score, catalyst, magnitude, horizon, credibility, headline = row
            # Trim headline if too long
            short_headline = headline if len(headline) < 40 else headline[:37] + "..."
            print(f"{ticker or 'N/A':<8} | {company or 'N/A':<15} | {score:<6.2f} | {magnitude or 'N/A':<10} | {horizon or 'N/A':<10} | {credibility or 0:<4} | {catalyst or 'N/A':<12} | {short_headline}")
            
    except Exception as e:
        print(f"Error querying sentiment_reports: {e}")
    finally:
        conn.close()

def view_company_impacts():
    if not os.path.exists(DB_NAME):
        return
        
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT transaction_id, ticker, company_name, impact_direction, impact_directness, explanation FROM company_impacts")
        rows = cursor.fetchall()
        
        print("\n=== COMPANY IMPACT DETAILS ===")
        if not rows:
            print("No records found in company_impacts table.")
            return
            
        print(f"{'Ticker':<8} | {'Company':<15} | {'Direction':<10} | {'Directness':<10} | {'Explanation'}")
        print_separator()
        for row in rows:
            tx_id, ticker, company, direction, directness, explanation = row
            short_explanation = explanation if len(explanation) < 50 else explanation[:47] + "..."
            print(f"{ticker or 'N/A':<8} | {company or 'N/A':<15} | {direction or 'N/A':<10} | {directness or 'N/A':<10} | {short_explanation}")
            
    except Exception as e:
        print(f"Error querying company_impacts: {e}")
    finally:
        conn.close()

def view_cache():
    if not os.path.exists(CACHE_DB_NAME):
        print(f"Cache database {CACHE_DB_NAME} does not exist.")
        return
        
    conn = sqlite3.connect(CACHE_DB_NAME)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT md5_hash, created_at FROM headline_cache LIMIT 10")
        rows = cursor.fetchall()
        
        print("\n=== HEADLINE CACHE (First 10) ===")
        if not rows:
            print("No records found in headline_cache table.")
            return
            
        print(f"{'MD5 Hash':<34} | {'Created At'}")
        print_separator()
        for row in rows:
            md5_hash, created_at = row
            print(f"{md5_hash:<34} | {created_at}")
            
    except Exception as e:
        print(f"Error querying cache: {e}")
    finally:
        conn.close()

def view_quantitative_matrix():
    if not os.path.exists(DB_NAME):
        return
        
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
        SELECT 
            s.ticker, 
            s.sentiment_score, 
            s.catalyst_type,
            COALESCE(t.rsi_14, 'N/A') as rsi,
            COALESCE(t.atr, 'N/A') as atr,
            COALESCE(f.health_score, 'N/A') as health,
            COALESCE(f.held_percent_institutions, 'N/A') as held_inst,
            COALESCE(f.short_percent_of_float, 'N/A') as short_float,
            COALESCE(m.spy_above_ema200, 'N/A') as spy_trend,
            COALESCE(m.vix_high, 'N/A') as vix_high,
            COALESCE(o.entry_price, 'N/A') as entry,
            COALESCE(o.pct_change_15m, 'N/A') as chg_15m,
            COALESCE(o.pct_change_1h, 'N/A') as chg_1h,
            COALESCE(o.pct_change_1d, 'N/A') as chg_1d
        FROM sentiment_reports s
        LEFT JOIN technical_signals t ON s.transaction_id = t.transaction_id
        LEFT JOIN company_fundamentals f ON s.ticker = f.ticker
        LEFT JOIN market_regime m ON s.transaction_id = m.transaction_id
        LEFT JOIN trade_outcomes o ON s.transaction_id = o.transaction_id
        ORDER BY s.discovered_timestamp DESC
        """)
        rows = cursor.fetchall()
        
        print("\n=== QUANTITATIVE ML FEATURE MATRIX ===")
        if not rows:
            print("No records found.")
            return
            
        print(f"{'Ticker':<8} | {'Sentiment':<9} | {'RSI':<5} | {'ATR':<6} | {'Health':<6} | {'Inst%':<5} | {'Short%':<6} | {'SPY':<4} | {'VIX':<4} | {'Entry':<8} | {'+15m%':<6} | {'+1d%':<6} | {'Catalyst'}")
        print_separator()
        for row in rows:
            ticker, sentiment, catalyst, rsi, atr, health, held_inst, short_float, spy_trend, vix_high, entry, chg_15m, chg_1h, chg_1d = row
            
            # Formatter helpers
            rsi_str = f"{rsi:.1f}" if isinstance(rsi, float) else str(rsi)
            atr_str = f"{atr:.2f}" if isinstance(atr, float) else str(atr)
            health_str = str(health)
            held_inst_str = f"{held_inst * 100:.0f}%" if isinstance(held_inst, float) else str(held_inst)
            short_float_str = f"{short_float * 100:.1f}%" if isinstance(short_float, float) else str(short_float)
            spy_trend_str = "BULL" if spy_trend == 1 else ("BEAR" if spy_trend == 0 else str(spy_trend))
            vix_high_str = "FEAR" if vix_high == 1 else ("CALM" if vix_high == 0 else str(vix_high))
            entry_str = f"${entry:.2f}" if isinstance(entry, float) else str(entry)
            chg_15m_str = f"{chg_15m:+.2f}%" if isinstance(chg_15m, float) else str(chg_15m)
            chg_1d_str = f"{chg_1d:+.2f}%" if isinstance(chg_1d, float) else str(chg_1d)
            
            print(f"{ticker:<8} | {sentiment:<9.2f} | {rsi_str:<5} | {atr_str:<6} | {health_str:<6} | {held_inst_str:<5} | {short_float_str:<6} | {spy_trend_str:<4} | {vix_high_str:<4} | {entry_str:<8} | {chg_15m_str:<6} | {chg_1d_str:<6} | {catalyst or 'N/A'}")
            
    except Exception as e:
        print(f"Error querying quantitative matrix: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    print_separator("=", 100)
    print("Database Viewer Utility")
    print_separator("=", 100)
    view_sentiment_reports()
    view_company_impacts()
    view_quantitative_matrix()
    view_cache()
    print_separator("=", 100)
