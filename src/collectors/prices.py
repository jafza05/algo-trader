"""
Price data collection module.

Collects historical price data (OHLCV) from multiple sources.
Handles both adjusted and unadjusted prices for dividend analysis.
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Optional, Literal

import pandas as pd
import yfinance as yf
from tqdm import tqdm

logger = logging.getLogger(__name__)


# Check if Alpaca is configured
def _alpaca_available() -> bool:
    return bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"))


class PriceCollector:
    """
    Collects price data from multiple sources.
    
    Primary source: yfinance (free, good historical data)
    Optional: Alpaca (requires API key, better for recent/intraday)
    """
    
    def __init__(self, prefer_alpaca: bool = False):
        """
        Initialize price collector.
        
        Args:
            prefer_alpaca: If True and Alpaca is configured, use it as primary source
        """
        self.prefer_alpaca = prefer_alpaca and _alpaca_available()
        self.cache = {}
        
        if self.prefer_alpaca:
            self._init_alpaca()
    
    def _init_alpaca(self):
        """Initialize Alpaca client."""
        try:
            from alpaca.data import StockHistoricalDataClient
            
            self.alpaca_client = StockHistoricalDataClient(
                api_key=os.getenv("ALPACA_API_KEY"),
                secret_key=os.getenv("ALPACA_SECRET_KEY"),
            )
            logger.info("Alpaca client initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize Alpaca: {e}")
            self.prefer_alpaca = False
    
    def get_prices(
        self,
        ticker: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        interval: str = "1d",
        adjusted: bool = True,
    ) -> pd.DataFrame:
        """
        Get historical price data for a single ticker.
        
        Args:
            ticker: Stock/ETF symbol
            start_date: Start of date range (default: 2 years ago)
            end_date: End of date range (default: today)
            interval: Data interval ('1d', '1h', '5m', etc.)
            adjusted: If True, return dividend-adjusted prices
            
        Returns:
            DataFrame with columns: [date, open, high, low, close, volume, adj_close]
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=730)
        
        cache_key = f"{ticker}_{start_date.date()}_{end_date.date()}_{interval}_{adjusted}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        try:
            df = self._fetch_yfinance(ticker, start_date, end_date, interval)
            
            if df.empty:
                logger.warning(f"No price data found for {ticker}")
                return pd.DataFrame()
            
            self.cache[cache_key] = df
            return df
            
        except Exception as e:
            logger.error(f"Error fetching prices for {ticker}: {e}")
            return pd.DataFrame()
    
    def _fetch_yfinance(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime,
        interval: str,
    ) -> pd.DataFrame:
        """Fetch prices from yfinance."""
        stock = yf.Ticker(ticker)
        
        # yfinance uses different interval strings
        df = stock.history(
            start=start_date,
            end=end_date,
            interval=interval,
            auto_adjust=False,  # Get both adjusted and unadjusted
        )
        
        if df.empty:
            return pd.DataFrame()
        
        # Standardize column names
        df = df.reset_index()
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        
        # Rename 'adj close' to 'adj_close' if present
        if "adj_close" not in df.columns and "adj close" in df.columns:
            df = df.rename(columns={"adj close": "adj_close"})
        
        # Ensure we have the columns we need
        required_cols = ["date", "open", "high", "low", "close", "volume"]
        for col in required_cols:
            if col not in df.columns:
                if col == "date" and "datetime" in df.columns:
                    df = df.rename(columns={"datetime": "date"})
                else:
                    logger.warning(f"Missing column {col} for {ticker}")
        
        # Convert date to datetime without timezone
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        
        return df
    
    def get_prices_bulk(
        self,
        tickers: list[str],
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        interval: str = "1d",
        show_progress: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """
        Get price data for multiple tickers.
        
        Args:
            tickers: List of symbols
            start_date: Start date
            end_date: End date
            interval: Data interval
            show_progress: Show progress bar
            
        Returns:
            Dict mapping ticker to price DataFrame
        """
        results = {}
        
        iterator = tqdm(tickers, desc="Collecting prices") if show_progress else tickers
        
        for ticker in iterator:
            df = self.get_prices(ticker, start_date, end_date, interval)
            if not df.empty:
                results[ticker] = df
        
        return results
    
    def get_prices_around_date(
        self,
        ticker: str,
        target_date: datetime,
        days_before: int = 5,
        days_after: int = 5,
    ) -> pd.DataFrame:
        """
        Get prices in a window around a specific date.
        
        Useful for analyzing price behavior around ex-dates.
        
        Args:
            ticker: Stock/ETF symbol
            target_date: The date to center the window on
            days_before: Trading days before target
            days_after: Trading days after target
            
        Returns:
            DataFrame with prices and a 'days_from_target' column
        """
        # Fetch extra days to account for weekends/holidays
        buffer = max(days_before, days_after) * 2
        start = target_date - timedelta(days=buffer)
        end = target_date + timedelta(days=buffer)
        
        df = self.get_prices(ticker, start, end)
        
        if df.empty:
            return df
        
        # Find the closest trading day to target
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        
        # Calculate trading days from target
        target_idx = df[df["date"] <= target_date].index[-1] if not df[df["date"] <= target_date].empty else df.index[0]
        
        df["days_from_target"] = range(-target_idx, len(df) - target_idx)
        
        # Filter to requested window
        df = df[
            (df["days_from_target"] >= -days_before) & 
            (df["days_from_target"] <= days_after)
        ]
        
        return df
    
    def get_overnight_return(
        self,
        ticker: str,
        date: datetime,
    ) -> Optional[float]:
        """
        Calculate overnight return (previous close to current open).
        
        This is the key metric for dividend capture - the overnight
        gap on ex-date should theoretically equal the dividend.
        
        Args:
            ticker: Stock/ETF symbol
            date: The date to calculate overnight return for
            
        Returns:
            Overnight return as decimal (e.g., -0.02 for -2%), or None if data unavailable
        """
        df = self.get_prices_around_date(ticker, date, days_before=2, days_after=1)
        
        if df.empty or len(df) < 2:
            return None
        
        # Get the row for target date and previous day
        target_row = df[df["date"].dt.date == date.date()]
        prev_rows = df[df["date"].dt.date < date.date()]
        
        if target_row.empty or prev_rows.empty:
            return None
        
        prev_close = prev_rows.iloc[-1]["close"]
        curr_open = target_row.iloc[0]["open"]
        
        if prev_close == 0:
            return None
        
        return (curr_open - prev_close) / prev_close
    
    def get_intraday_return(
        self,
        ticker: str,
        date: datetime,
    ) -> Optional[float]:
        """
        Calculate intraday return (open to close).
        
        Args:
            ticker: Stock/ETF symbol
            date: The date to calculate return for
            
        Returns:
            Intraday return as decimal, or None if data unavailable
        """
        df = self.get_prices_around_date(ticker, date, days_before=0, days_after=1)
        
        if df.empty:
            return None
        
        target_row = df[df["date"].dt.date == date.date()]
        
        if target_row.empty:
            return None
        
        open_price = target_row.iloc[0]["open"]
        close_price = target_row.iloc[0]["close"]
        
        if open_price == 0:
            return None
        
        return (close_price - open_price) / open_price
