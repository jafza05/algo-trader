"""
Database storage module.

Provides SQLite-based persistence for collected data.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)


class Database:
    """
    SQLite database for storing collected data.
    
    Tables:
        - dividends: Dividend events (ex-date, amount, ticker)
        - prices: Daily OHLCV data
        - options_snapshots: Options chain snapshots
        - anomalies: Detected anomalies
    """
    
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file.
                     Default: data/db/anomalies.db
        """
        if db_path is None:
            # Default to data/db directory relative to project root
            data_dir = os.getenv("DATA_DIR", "data")
            db_dir = Path(data_dir) / "db"
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = str(db_dir / "anomalies.db")
        
        self.db_path = db_path
        self.engine = create_engine(f"sqlite:///{db_path}")
        
        self._init_tables()
        logger.info(f"Database initialized at {db_path}")
    
    def _init_tables(self):
        """Create tables if they don't exist."""
        with self.engine.connect() as conn:
            # Dividends table
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS dividends (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    amount REAL NOT NULL,
                    type TEXT DEFAULT 'regular',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(date, ticker)
                )
            """))
            
            # Prices table
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS prices (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume INTEGER,
                    adj_close REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(date, ticker)
                )
            """))
            
            # Dividend gap metrics table
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS dividend_gaps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ex_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    dividend_amount REAL NOT NULL,
                    prev_close REAL,
                    ex_open REAL,
                    ex_close REAL,
                    overnight_return REAL,
                    expected_return REAL,
                    gap_vs_dividend REAL,
                    benchmark_return REAL,
                    adjusted_gap REAL,
                    intraday_return REAL,
                    full_day_return REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ex_date, ticker)
                )
            """))
            
            # Anomalies table
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS anomalies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detected_at TEXT NOT NULL,
                    anomaly_type TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    metric_value REAL,
                    expected_value REAL,
                    deviation REAL,
                    significance REAL,
                    details TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """))
            
            # Create indexes
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_dividends_ticker ON dividends(ticker)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_dividends_date ON dividends(date)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_prices_ticker ON prices(ticker)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_prices_date ON prices(date)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_gaps_ticker ON dividend_gaps(ticker)"))
            
            conn.commit()
    
    def save_dividends(self, df: pd.DataFrame) -> int:
        """
        Save dividend data to database.
        
        Args:
            df: DataFrame with columns [date, ticker, amount, type]
            
        Returns:
            Number of rows inserted
        """
        if df.empty:
            return 0
        
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        
        # Use INSERT OR REPLACE to handle duplicates
        rows_before = self._count_rows("dividends")
        
        df.to_sql(
            "dividends",
            self.engine,
            if_exists="append",
            index=False,
            method="multi",
        )
        
        rows_after = self._count_rows("dividends")
        return rows_after - rows_before
    
    def save_prices(self, df: pd.DataFrame, ticker: str) -> int:
        """
        Save price data to database.
        
        Args:
            df: DataFrame with OHLCV data
            ticker: Ticker symbol
            
        Returns:
            Number of rows inserted
        """
        if df.empty:
            return 0
        
        df = df.copy()
        df["ticker"] = ticker
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        
        # Select only the columns we need
        cols = ["date", "ticker", "open", "high", "low", "close", "volume"]
        if "adj_close" in df.columns:
            cols.append("adj_close")
        
        df = df[[c for c in cols if c in df.columns]]
        
        rows_before = self._count_rows("prices")
        
        # Delete existing data for this ticker in this date range
        min_date = df["date"].min()
        max_date = df["date"].max()
        
        with self.engine.connect() as conn:
            conn.execute(text("""
                DELETE FROM prices 
                WHERE ticker = :ticker AND date >= :min_date AND date <= :max_date
            """), {"ticker": ticker, "min_date": min_date, "max_date": max_date})
            conn.commit()
        
        df.to_sql(
            "prices",
            self.engine,
            if_exists="append",
            index=False,
        )
        
        rows_after = self._count_rows("prices")
        return rows_after - rows_before
    
    def save_dividend_gaps(self, df: pd.DataFrame) -> int:
        """
        Save dividend gap metrics to database.
        
        Args:
            df: DataFrame with gap metrics
            
        Returns:
            Number of rows inserted
        """
        if df.empty:
            return 0
        
        df = df.copy()
        df["ex_date"] = pd.to_datetime(df["ex_date"]).dt.strftime("%Y-%m-%d")
        
        # Delete existing data for these ticker/date combos
        for _, row in df.iterrows():
            with self.engine.connect() as conn:
                conn.execute(text("""
                    DELETE FROM dividend_gaps 
                    WHERE ticker = :ticker AND ex_date = :ex_date
                """), {"ticker": row["ticker"], "ex_date": row["ex_date"]})
                conn.commit()
        
        rows_before = self._count_rows("dividend_gaps")
        
        df.to_sql(
            "dividend_gaps",
            self.engine,
            if_exists="append",
            index=False,
        )
        
        rows_after = self._count_rows("dividend_gaps")
        return rows_after - rows_before
    
    def save_anomaly(
        self,
        anomaly_type: str,
        ticker: str,
        metric_name: str,
        metric_value: float,
        expected_value: float,
        significance: float,
        details: Optional[str] = None,
    ) -> None:
        """Save a detected anomaly."""
        with self.engine.connect() as conn:
            conn.execute(text("""
                INSERT INTO anomalies 
                (detected_at, anomaly_type, ticker, metric_name, metric_value, 
                 expected_value, deviation, significance, details)
                VALUES (:detected_at, :anomaly_type, :ticker, :metric_name, 
                        :metric_value, :expected_value, :deviation, :significance, :details)
            """), {
                "detected_at": datetime.now().isoformat(),
                "anomaly_type": anomaly_type,
                "ticker": ticker,
                "metric_name": metric_name,
                "metric_value": metric_value,
                "expected_value": expected_value,
                "deviation": metric_value - expected_value,
                "significance": significance,
                "details": details,
            })
            conn.commit()
    
    def get_dividends(
        self,
        ticker: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Retrieve dividend data from database.
        
        Args:
            ticker: Filter by ticker (optional)
            start_date: Filter by start date (optional)
            end_date: Filter by end date (optional)
            
        Returns:
            DataFrame with dividend data
        """
        query = "SELECT * FROM dividends WHERE 1=1"
        params = {}
        
        if ticker:
            query += " AND ticker = :ticker"
            params["ticker"] = ticker
        if start_date:
            query += " AND date >= :start_date"
            params["start_date"] = start_date
        if end_date:
            query += " AND date <= :end_date"
            params["end_date"] = end_date
        
        query += " ORDER BY date, ticker"
        
        return pd.read_sql(text(query), self.engine, params=params)
    
    def get_prices(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Retrieve price data from database."""
        query = "SELECT * FROM prices WHERE ticker = :ticker"
        params = {"ticker": ticker}
        
        if start_date:
            query += " AND date >= :start_date"
            params["start_date"] = start_date
        if end_date:
            query += " AND date <= :end_date"
            params["end_date"] = end_date
        
        query += " ORDER BY date"
        
        return pd.read_sql(text(query), self.engine, params=params)
    
    def get_dividend_gaps(
        self,
        ticker: Optional[str] = None,
        min_events: int = 1,
    ) -> pd.DataFrame:
        """Retrieve dividend gap metrics from database."""
        query = "SELECT * FROM dividend_gaps WHERE 1=1"
        params = {}
        
        if ticker:
            query += " AND ticker = :ticker"
            params["ticker"] = ticker
        
        query += " ORDER BY ticker, ex_date"
        
        df = pd.read_sql(text(query), self.engine, params=params)
        
        if min_events > 1:
            # Filter to tickers with enough events
            counts = df.groupby("ticker").size()
            valid_tickers = counts[counts >= min_events].index
            df = df[df["ticker"].isin(valid_tickers)]
        
        return df
    
    def get_anomalies(
        self,
        anomaly_type: Optional[str] = None,
        ticker: Optional[str] = None,
        since: Optional[str] = None,
    ) -> pd.DataFrame:
        """Retrieve detected anomalies from database."""
        query = "SELECT * FROM anomalies WHERE 1=1"
        params = {}
        
        if anomaly_type:
            query += " AND anomaly_type = :anomaly_type"
            params["anomaly_type"] = anomaly_type
        if ticker:
            query += " AND ticker = :ticker"
            params["ticker"] = ticker
        if since:
            query += " AND detected_at >= :since"
            params["since"] = since
        
        query += " ORDER BY detected_at DESC"
        
        return pd.read_sql(text(query), self.engine, params=params)
    
    def get_summary_stats(self) -> dict:
        """Get summary statistics about stored data."""
        with self.engine.connect() as conn:
            stats = {
                "dividends": {
                    "total_rows": conn.execute(text("SELECT COUNT(*) FROM dividends")).scalar(),
                    "unique_tickers": conn.execute(text("SELECT COUNT(DISTINCT ticker) FROM dividends")).scalar(),
                    "date_range": conn.execute(text("SELECT MIN(date), MAX(date) FROM dividends")).fetchone(),
                },
                "prices": {
                    "total_rows": conn.execute(text("SELECT COUNT(*) FROM prices")).scalar(),
                    "unique_tickers": conn.execute(text("SELECT COUNT(DISTINCT ticker) FROM prices")).scalar(),
                    "date_range": conn.execute(text("SELECT MIN(date), MAX(date) FROM prices")).fetchone(),
                },
                "dividend_gaps": {
                    "total_rows": conn.execute(text("SELECT COUNT(*) FROM dividend_gaps")).scalar(),
                    "unique_tickers": conn.execute(text("SELECT COUNT(DISTINCT ticker) FROM dividend_gaps")).scalar(),
                },
                "anomalies": {
                    "total_rows": conn.execute(text("SELECT COUNT(*) FROM anomalies")).scalar(),
                },
            }
        return stats
    
    def _count_rows(self, table: str) -> int:
        """Count rows in a table."""
        with self.engine.connect() as conn:
            return conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
