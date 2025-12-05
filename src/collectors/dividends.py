"""
Dividend data collection module.

Collects dividend history including ex-dates, pay dates, and amounts
from multiple sources (yfinance primary, web scraping as backup).
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf
from tqdm import tqdm

logger = logging.getLogger(__name__)


class DividendCollector:
    """
    Collects dividend data from multiple sources.
    
    Primary source: yfinance
    Backup: Web scraping (TODO)
    """
    
    def __init__(self):
        self.cache = {}
    
    def get_dividends(
        self,
        ticker: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Get dividend history for a single ticker.
        
        Args:
            ticker: Stock/ETF symbol
            start_date: Start of date range (default: 2 years ago)
            end_date: End of date range (default: today)
            
        Returns:
            DataFrame with columns: [date, ticker, amount, type]
            where date is the ex-dividend date
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=730)
        
        cache_key = f"{ticker}_{start_date.date()}_{end_date.date()}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        try:
            stock = yf.Ticker(ticker)
            dividends = stock.dividends
            
            if dividends.empty:
                logger.warning(f"No dividend data found for {ticker}")
                return pd.DataFrame(columns=["date", "ticker", "amount", "type"])
            
            # Convert to DataFrame with our schema
            df = dividends.reset_index()
            df.columns = ["date", "amount"]
            df["ticker"] = ticker
            df["type"] = "regular"  # yfinance doesn't distinguish types
            
            # Filter to date range
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
            
            # Reorder columns
            df = df[["date", "ticker", "amount", "type"]]
            
            self.cache[cache_key] = df
            return df
            
        except Exception as e:
            logger.error(f"Error fetching dividends for {ticker}: {e}")
            return pd.DataFrame(columns=["date", "ticker", "amount", "type"])
    
    def get_dividends_bulk(
        self,
        tickers: list[str],
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        show_progress: bool = True,
    ) -> pd.DataFrame:
        """
        Get dividend history for multiple tickers.
        
        Args:
            tickers: List of stock/ETF symbols
            start_date: Start of date range
            end_date: End of date range
            show_progress: Show progress bar
            
        Returns:
            Combined DataFrame with dividends from all tickers
        """
        all_dividends = []
        
        iterator = tqdm(tickers, desc="Collecting dividends") if show_progress else tickers
        
        for ticker in iterator:
            df = self.get_dividends(ticker, start_date, end_date)
            if not df.empty:
                all_dividends.append(df)
        
        if not all_dividends:
            return pd.DataFrame(columns=["date", "ticker", "amount", "type"])
        
        combined = pd.concat(all_dividends, ignore_index=True)
        combined = combined.sort_values(["date", "ticker"]).reset_index(drop=True)
        
        return combined
    
    def get_dividend_calendar(
        self,
        tickers: list[str],
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Get a calendar view of upcoming/past ex-dates.
        
        Returns DataFrame pivoted by date with tickers as columns,
        useful for seeing which tickers have ex-dates on which days.
        """
        dividends = self.get_dividends_bulk(tickers, start_date, end_date, show_progress=False)
        
        if dividends.empty:
            return pd.DataFrame()
        
        # Pivot to calendar view
        calendar = dividends.pivot_table(
            index="date",
            columns="ticker",
            values="amount",
            aggfunc="sum"
        )
        
        return calendar
    
    def get_dividend_frequency(self, ticker: str, lookback_days: int = 365) -> dict:
        """
        Analyze dividend frequency for a ticker.
        
        Returns dict with:
            - frequency: 'weekly', 'monthly', 'quarterly', 'annual', or 'irregular'
            - avg_days_between: average days between dividends
            - count: number of dividends in period
            - total_amount: sum of dividends
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=lookback_days)
        
        df = self.get_dividends(ticker, start_date, end_date)
        
        if df.empty or len(df) < 2:
            return {
                "frequency": "unknown",
                "avg_days_between": None,
                "count": len(df),
                "total_amount": df["amount"].sum() if not df.empty else 0,
            }
        
        # Calculate days between dividends
        df = df.sort_values("date")
        days_between = df["date"].diff().dt.days.dropna()
        avg_days = days_between.mean()
        
        # Classify frequency
        if avg_days <= 10:
            frequency = "weekly"
        elif avg_days <= 35:
            frequency = "monthly"
        elif avg_days <= 100:
            frequency = "quarterly"
        elif avg_days <= 380:
            frequency = "annual"
        else:
            frequency = "irregular"
        
        return {
            "frequency": frequency,
            "avg_days_between": round(avg_days, 1),
            "count": len(df),
            "total_amount": round(df["amount"].sum(), 4),
        }
    
    def classify_universe(self, tickers: list[str]) -> dict[str, list[str]]:
        """
        Classify tickers by dividend frequency.
        
        Returns dict mapping frequency to list of tickers.
        """
        classification = {
            "weekly": [],
            "monthly": [],
            "quarterly": [],
            "annual": [],
            "irregular": [],
            "unknown": [],
        }
        
        for ticker in tqdm(tickers, desc="Classifying tickers"):
            info = self.get_dividend_frequency(ticker)
            classification[info["frequency"]].append(ticker)
        
        return classification
