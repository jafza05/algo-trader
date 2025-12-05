"""
Options data collection module.

Collects options chain data including quotes, IV, and greeks.
Uses Alpaca for historical data (Feb 2024+) and yfinance for current chains.
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def _alpaca_available() -> bool:
    return bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"))


class OptionsCollector:
    """
    Collects options chain data from multiple sources.
    
    Sources:
        - Alpaca: Historical options data (Feb 2024+), real-time quotes
        - yfinance: Current options chains (no historical)
    """
    
    def __init__(self):
        self.alpaca_client = None
        self._init_alpaca()
    
    def _init_alpaca(self):
        """Initialize Alpaca options client if credentials available."""
        if not _alpaca_available():
            logger.info("Alpaca credentials not found - options data will be limited")
            return
        
        try:
            from alpaca.data import OptionHistoricalDataClient
            
            self.alpaca_client = OptionHistoricalDataClient(
                api_key=os.getenv("ALPACA_API_KEY"),
                secret_key=os.getenv("ALPACA_SECRET_KEY"),
            )
            logger.info("Alpaca options client initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize Alpaca options client: {e}")
    
    def get_current_chain(self, ticker: str) -> pd.DataFrame:
        """
        Get current options chain from yfinance.
        
        Args:
            ticker: Underlying stock/ETF symbol
            
        Returns:
            DataFrame with all available options (calls and puts)
        """
        try:
            import yfinance as yf
            
            stock = yf.Ticker(ticker)
            expirations = stock.options
            
            if not expirations:
                logger.warning(f"No options available for {ticker}")
                return pd.DataFrame()
            
            all_options = []
            
            for exp in expirations:
                try:
                    chain = stock.option_chain(exp)
                    
                    # Process calls
                    calls = chain.calls.copy()
                    calls["type"] = "call"
                    calls["expiration"] = exp
                    calls["underlying"] = ticker
                    
                    # Process puts
                    puts = chain.puts.copy()
                    puts["type"] = "put"
                    puts["expiration"] = exp
                    puts["underlying"] = ticker
                    
                    all_options.extend([calls, puts])
                    
                except Exception as e:
                    logger.warning(f"Error fetching {exp} options for {ticker}: {e}")
                    continue
            
            if not all_options:
                return pd.DataFrame()
            
            df = pd.concat(all_options, ignore_index=True)
            
            # Standardize column names
            df.columns = [c.lower().replace(" ", "_") for c in df.columns]
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching options chain for {ticker}: {e}")
            return pd.DataFrame()
    
    def get_historical_quotes(
        self,
        option_symbol: str,
        start_date: datetime,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Get historical options quotes from Alpaca.
        
        Note: Alpaca only has options data from Feb 2024 onwards.
        
        Args:
            option_symbol: OCC option symbol (e.g., 'AAPL240315C00172500')
            start_date: Start date for historical data
            end_date: End date (default: today)
            
        Returns:
            DataFrame with historical quotes
        """
        if not self.alpaca_client:
            logger.warning("Alpaca client not available for historical options data")
            return pd.DataFrame()
        
        # Alpaca options data starts Feb 2024
        min_date = datetime(2024, 2, 1)
        if start_date < min_date:
            logger.warning(f"Alpaca options data only available from {min_date.date()}")
            start_date = min_date
        
        if end_date is None:
            end_date = datetime.now()
        
        try:
            from alpaca.data.requests import OptionBarsRequest
            from alpaca.data.timeframe import TimeFrame
            
            request = OptionBarsRequest(
                symbol_or_symbols=option_symbol,
                start=start_date,
                end=end_date,
                timeframe=TimeFrame.Day,
            )
            
            bars = self.alpaca_client.get_option_bars(request)
            
            if not bars or option_symbol not in bars:
                return pd.DataFrame()
            
            df = bars[option_symbol].df.reset_index()
            return df
            
        except Exception as e:
            logger.error(f"Error fetching historical options for {option_symbol}: {e}")
            return pd.DataFrame()
    
    def get_historical_bars_bulk(
        self,
        option_symbols: list[str],
        start_date: datetime,
        end_date: Optional[datetime] = None,
    ) -> dict[str, pd.DataFrame]:
        """
        Get historical bars for multiple option symbols.
        
        Args:
            option_symbols: List of OCC option symbols
            start_date: Start date
            end_date: End date
            
        Returns:
            Dict mapping symbol to DataFrame
        """
        if not self.alpaca_client:
            logger.warning("Alpaca client not available")
            return {}
        
        min_date = datetime(2024, 2, 1)
        if start_date < min_date:
            start_date = min_date
        
        if end_date is None:
            end_date = datetime.now()
        
        try:
            from alpaca.data.requests import OptionBarsRequest
            from alpaca.data.timeframe import TimeFrame
            
            request = OptionBarsRequest(
                symbol_or_symbols=option_symbols,
                start=start_date,
                end=end_date,
                timeframe=TimeFrame.Day,
            )
            
            bars = self.alpaca_client.get_option_bars(request)
            
            results = {}
            for symbol in option_symbols:
                if symbol in bars:
                    results[symbol] = bars[symbol].df.reset_index()
            
            return results
            
        except Exception as e:
            logger.error(f"Error fetching bulk options data: {e}")
            return {}
    
    def get_iv_surface(
        self,
        ticker: str,
        reference_price: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Calculate implied volatility surface from current chain.
        
        Args:
            ticker: Underlying symbol
            reference_price: Current underlying price (fetched if not provided)
            
        Returns:
            DataFrame with IV by strike and expiration
        """
        chain = self.get_current_chain(ticker)
        
        if chain.empty:
            return pd.DataFrame()
        
        # Get reference price if not provided
        if reference_price is None:
            try:
                import yfinance as yf
                stock = yf.Ticker(ticker)
                reference_price = stock.info.get("regularMarketPrice") or stock.info.get("previousClose")
            except:
                logger.warning(f"Could not get reference price for {ticker}")
                return pd.DataFrame()
        
        if reference_price is None:
            return pd.DataFrame()
        
        # Calculate moneyness
        chain["moneyness"] = chain["strike"] / reference_price
        
        # Filter to reasonable range (50% to 150% of spot)
        chain = chain[(chain["moneyness"] >= 0.5) & (chain["moneyness"] <= 1.5)]
        
        # Pivot to surface format
        if "impliedvolatility" in chain.columns:
            surface = chain.pivot_table(
                index="strike",
                columns="expiration",
                values="impliedvolatility",
                aggfunc="mean"
            )
            return surface
        
        logger.warning(f"No IV data available for {ticker}")
        return pd.DataFrame()
    
    def find_iv_anomalies(
        self,
        ticker: str,
        threshold: float = 0.05,
    ) -> pd.DataFrame:
        """
        Find strikes where IV deviates significantly from neighbors.
        
        Args:
            ticker: Underlying symbol
            threshold: Minimum IV deviation to flag (e.g., 0.05 = 5%)
            
        Returns:
            DataFrame with anomalous strikes
        """
        chain = self.get_current_chain(ticker)
        
        if chain.empty or "impliedvolatility" not in chain.columns:
            return pd.DataFrame()
        
        anomalies = []
        
        for exp in chain["expiration"].unique():
            for opt_type in ["call", "put"]:
                subset = chain[
                    (chain["expiration"] == exp) & 
                    (chain["type"] == opt_type)
                ].sort_values("strike").copy()
                
                if len(subset) < 5:
                    continue
                
                # Calculate rolling median IV
                subset["iv_median"] = subset["impliedvolatility"].rolling(
                    window=5, center=True, min_periods=3
                ).median()
                
                # Find deviations
                subset["iv_deviation"] = (
                    subset["impliedvolatility"] - subset["iv_median"]
                ).abs()
                
                # Flag anomalies
                anomalous = subset[subset["iv_deviation"] > threshold]
                
                if not anomalous.empty:
                    anomalous = anomalous[[
                        "underlying", "expiration", "type", "strike",
                        "impliedvolatility", "iv_median", "iv_deviation",
                        "bid", "ask", "volume", "openinterest"
                    ]].copy()
                    anomalies.append(anomalous)
        
        if not anomalies:
            return pd.DataFrame()
        
        return pd.concat(anomalies, ignore_index=True)
    
    def calculate_put_call_parity_deviation(
        self,
        ticker: str,
        risk_free_rate: float = 0.05,
    ) -> pd.DataFrame:
        """
        Check for put-call parity violations.
        
        Put-Call Parity: C - P = S - K*e^(-rT) - PV(Dividends)
        
        Args:
            ticker: Underlying symbol
            risk_free_rate: Annual risk-free rate
            
        Returns:
            DataFrame with parity deviations by strike/expiration
        """
        chain = self.get_current_chain(ticker)
        
        if chain.empty:
            return pd.DataFrame()
        
        # Get current price
        try:
            import yfinance as yf
            stock = yf.Ticker(ticker)
            spot = stock.info.get("regularMarketPrice") or stock.info.get("previousClose")
        except:
            return pd.DataFrame()
        
        if spot is None:
            return pd.DataFrame()
        
        results = []
        
        for exp in chain["expiration"].unique():
            calls = chain[(chain["expiration"] == exp) & (chain["type"] == "call")]
            puts = chain[(chain["expiration"] == exp) & (chain["type"] == "put")]
            
            # Calculate time to expiration
            exp_date = pd.to_datetime(exp)
            T = (exp_date - datetime.now()).days / 365
            
            if T <= 0:
                continue
            
            discount = np.exp(-risk_free_rate * T)
            
            for strike in calls["strike"].unique():
                call_row = calls[calls["strike"] == strike]
                put_row = puts[puts["strike"] == strike]
                
                if call_row.empty or put_row.empty:
                    continue
                
                # Use mid prices
                call_mid = (call_row["bid"].iloc[0] + call_row["ask"].iloc[0]) / 2
                put_mid = (put_row["bid"].iloc[0] + put_row["ask"].iloc[0]) / 2
                
                # Synthetic forward
                synthetic = call_mid - put_mid + strike * discount
                
                # Deviation from spot
                deviation = synthetic - spot
                deviation_pct = deviation / spot
                
                results.append({
                    "ticker": ticker,
                    "expiration": exp,
                    "strike": strike,
                    "days_to_exp": int(T * 365),
                    "call_mid": call_mid,
                    "put_mid": put_mid,
                    "synthetic_forward": synthetic,
                    "spot": spot,
                    "deviation": deviation,
                    "deviation_pct": deviation_pct,
                })
        
        if not results:
            return pd.DataFrame()
        
        return pd.DataFrame(results)
