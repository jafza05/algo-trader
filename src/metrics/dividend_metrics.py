"""
Dividend metrics calculation module.

Calculates various metrics around ex-dividend dates:
- Simple gap (close-to-open)
- Adjusted gap (vs benchmark)
- Multi-day gap
- Statistical summaries
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from ..collectors import DividendCollector, PriceCollector

logger = logging.getLogger(__name__)


class DividendMetrics:
    """
    Calculate metrics around ex-dividend dates.
    
    Key metrics:
    - overnight_return: (Open_ex - Close_prev) / Close_prev
    - gap_vs_dividend: overnight_return / (-dividend_yield)
        - 1.0 = efficient (drops exactly dividend amount)
        - <1.0 = under-drops (potential capture opportunity)
        - >1.0 = over-drops
    - adjusted_gap: overnight_return - benchmark_overnight_return
    """
    
    def __init__(
        self,
        dividend_collector: Optional[DividendCollector] = None,
        price_collector: Optional[PriceCollector] = None,
        benchmark: str = "SPY",
    ):
        self.dividend_collector = dividend_collector or DividendCollector()
        self.price_collector = price_collector or PriceCollector()
        self.benchmark = benchmark
    
    def calculate_gap_metrics(
        self,
        ticker: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Calculate gap metrics for all ex-dates of a ticker.
        
        Args:
            ticker: Stock/ETF symbol
            start_date: Start of analysis period
            end_date: End of analysis period
            
        Returns:
            DataFrame with gap metrics for each ex-date
        """
        # Get dividends
        dividends = self.dividend_collector.get_dividends(ticker, start_date, end_date)
        
        if dividends.empty:
            logger.warning(f"No dividends found for {ticker}")
            return pd.DataFrame()
        
        # Get prices
        prices = self.price_collector.get_prices(ticker, start_date, end_date)
        
        if prices.empty:
            logger.warning(f"No price data found for {ticker}")
            return pd.DataFrame()
        
        # Get benchmark prices for adjusted calculation
        benchmark_prices = self.price_collector.get_prices(self.benchmark, start_date, end_date)
        
        results = []
        
        for _, div_row in dividends.iterrows():
            ex_date = pd.to_datetime(div_row["date"])
            div_amount = div_row["amount"]
            
            metrics = self._calculate_single_gap(
                ticker=ticker,
                ex_date=ex_date,
                div_amount=div_amount,
                prices=prices,
                benchmark_prices=benchmark_prices,
            )
            
            if metrics:
                results.append(metrics)
        
        if not results:
            return pd.DataFrame()
        
        return pd.DataFrame(results)
    
    def _calculate_single_gap(
        self,
        ticker: str,
        ex_date: datetime,
        div_amount: float,
        prices: pd.DataFrame,
        benchmark_prices: pd.DataFrame,
    ) -> Optional[dict]:
        """Calculate gap metrics for a single ex-date."""
        prices = prices.copy()
        prices["date"] = pd.to_datetime(prices["date"])
        
        # Find ex-date and previous trading day
        ex_day_prices = prices[prices["date"].dt.date == ex_date.date()]
        prev_prices = prices[prices["date"].dt.date < ex_date.date()].tail(1)
        
        if ex_day_prices.empty or prev_prices.empty:
            return None
        
        prev_close = prev_prices.iloc[0]["close"]
        ex_open = ex_day_prices.iloc[0]["open"]
        ex_close = ex_day_prices.iloc[0]["close"]
        
        if prev_close == 0:
            return None
        
        # Calculate overnight return
        overnight_return = (ex_open - prev_close) / prev_close
        
        # Calculate expected return (negative dividend yield)
        expected_return = -div_amount / prev_close
        
        # Gap vs dividend (1.0 = efficient, <1.0 = under-drops)
        if expected_return != 0:
            gap_vs_dividend = overnight_return / expected_return
        else:
            gap_vs_dividend = None
        
        # Calculate benchmark return for same period
        benchmark_return = None
        adjusted_gap = None
        
        if not benchmark_prices.empty:
            bench = benchmark_prices.copy()
            bench["date"] = pd.to_datetime(bench["date"])
            
            bench_ex = bench[bench["date"].dt.date == ex_date.date()]
            bench_prev = bench[bench["date"].dt.date < ex_date.date()].tail(1)
            
            if not bench_ex.empty and not bench_prev.empty:
                bench_prev_close = bench_prev.iloc[0]["close"]
                bench_ex_open = bench_ex.iloc[0]["open"]
                
                if bench_prev_close != 0:
                    benchmark_return = (bench_ex_open - bench_prev_close) / bench_prev_close
                    adjusted_gap = overnight_return - benchmark_return
        
        # Calculate intraday recovery
        intraday_return = (ex_close - ex_open) / ex_open if ex_open != 0 else None
        
        # Full day return
        full_day_return = (ex_close - prev_close) / prev_close
        
        return {
            "ticker": ticker,
            "ex_date": ex_date,
            "dividend_amount": div_amount,
            "prev_close": prev_close,
            "ex_open": ex_open,
            "ex_close": ex_close,
            "overnight_return": overnight_return,
            "expected_return": expected_return,
            "gap_vs_dividend": gap_vs_dividend,
            "benchmark_return": benchmark_return,
            "adjusted_gap": adjusted_gap,
            "intraday_return": intraday_return,
            "full_day_return": full_day_return,
        }
    
    def calculate_gap_metrics_bulk(
        self,
        tickers: list[str],
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        show_progress: bool = True,
    ) -> pd.DataFrame:
        """
        Calculate gap metrics for multiple tickers.
        
        Args:
            tickers: List of symbols
            start_date: Start date
            end_date: End date
            show_progress: Show progress bar
            
        Returns:
            Combined DataFrame with metrics for all tickers
        """
        all_metrics = []
        
        iterator = tqdm(tickers, desc="Calculating gap metrics") if show_progress else tickers
        
        for ticker in iterator:
            try:
                df = self.calculate_gap_metrics(ticker, start_date, end_date)
                if not df.empty:
                    all_metrics.append(df)
            except Exception as e:
                logger.error(f"Error calculating metrics for {ticker}: {e}")
                continue
        
        if not all_metrics:
            return pd.DataFrame()
        
        return pd.concat(all_metrics, ignore_index=True)
    
    def summarize_ticker(self, gaps_df: pd.DataFrame, ticker: str) -> dict:
        """
        Generate summary statistics for a single ticker.
        
        Args:
            gaps_df: DataFrame from calculate_gap_metrics
            ticker: Ticker to summarize
            
        Returns:
            Dict with summary statistics
        """
        df = gaps_df[gaps_df["ticker"] == ticker].copy()
        
        if df.empty:
            return {"ticker": ticker, "error": "No data"}
        
        n = len(df)
        
        # Gap vs dividend statistics
        gap_ratios = df["gap_vs_dividend"].dropna()
        
        summary = {
            "ticker": ticker,
            "n_events": n,
            "date_range": f"{df['ex_date'].min().date()} to {df['ex_date'].max().date()}",
            
            # Central tendency
            "avg_gap_ratio": gap_ratios.mean() if len(gap_ratios) > 0 else None,
            "median_gap_ratio": gap_ratios.median() if len(gap_ratios) > 0 else None,
            
            # Dispersion
            "std_gap_ratio": gap_ratios.std() if len(gap_ratios) > 0 else None,
            "min_gap_ratio": gap_ratios.min() if len(gap_ratios) > 0 else None,
            "max_gap_ratio": gap_ratios.max() if len(gap_ratios) > 0 else None,
            
            # Consistency
            "pct_under_drops": (gap_ratios < 1.0).mean() if len(gap_ratios) > 0 else None,
            "pct_over_drops": (gap_ratios > 1.0).mean() if len(gap_ratios) > 0 else None,
            
            # Average amounts
            "avg_dividend": df["dividend_amount"].mean(),
            "avg_overnight_return": df["overnight_return"].mean(),
            "avg_adjusted_gap": df["adjusted_gap"].mean() if "adjusted_gap" in df.columns else None,
        }
        
        # Statistical test: is the mean gap ratio significantly different from 1.0?
        if len(gap_ratios) >= 5:
            t_stat, p_value = stats.ttest_1samp(gap_ratios, 1.0)
            summary["t_statistic"] = t_stat
            summary["p_value"] = p_value
            summary["significant_at_05"] = p_value < 0.05
        else:
            summary["t_statistic"] = None
            summary["p_value"] = None
            summary["significant_at_05"] = None
        
        return summary
    
    def summarize_all(self, gaps_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate summary statistics for all tickers in the dataset.
        
        Args:
            gaps_df: DataFrame from calculate_gap_metrics_bulk
            
        Returns:
            DataFrame with one row per ticker, sorted by potential opportunity
        """
        tickers = gaps_df["ticker"].unique()
        summaries = [self.summarize_ticker(gaps_df, t) for t in tickers]
        
        summary_df = pd.DataFrame(summaries)
        
        # Sort by statistical significance and direction
        # Prioritize: significant under-droppers (gap_ratio < 1, low p-value)
        summary_df["opportunity_score"] = 0.0
        
        mask = summary_df["p_value"].notna()
        summary_df.loc[mask, "opportunity_score"] = (
            (1 - summary_df.loc[mask, "avg_gap_ratio"]) *  # Magnitude of under-drop
            (1 - summary_df.loc[mask, "p_value"]) *  # Statistical significance
            summary_df.loc[mask, "n_events"] / 52  # Data confidence (normalize to ~1 year)
        )
        
        summary_df = summary_df.sort_values("opportunity_score", ascending=False)
        
        return summary_df
    
    def find_under_droppers(
        self,
        gaps_df: pd.DataFrame,
        min_events: int = 20,
        max_p_value: float = 0.05,
        max_gap_ratio: float = 0.95,
    ) -> pd.DataFrame:
        """
        Find tickers that consistently under-drop on ex-dates.
        
        These are the primary candidates for dividend capture strategies.
        
        Args:
            gaps_df: DataFrame from calculate_gap_metrics_bulk
            min_events: Minimum dividend events for statistical validity
            max_p_value: Maximum p-value for significance
            max_gap_ratio: Maximum average gap ratio (< 1.0 means under-drops)
            
        Returns:
            DataFrame with qualifying tickers
        """
        summary = self.summarize_all(gaps_df)
        
        candidates = summary[
            (summary["n_events"] >= min_events) &
            (summary["p_value"].notna()) &
            (summary["p_value"] <= max_p_value) &
            (summary["avg_gap_ratio"] <= max_gap_ratio)
        ].copy()
        
        return candidates.sort_values("opportunity_score", ascending=False)
    
    def find_over_droppers(
        self,
        gaps_df: pd.DataFrame,
        min_events: int = 20,
        max_p_value: float = 0.05,
        min_gap_ratio: float = 1.05,
    ) -> pd.DataFrame:
        """
        Find tickers that consistently over-drop on ex-dates.
        
        These might be candidates for buying on ex-date if they recover.
        
        Args:
            gaps_df: DataFrame from calculate_gap_metrics_bulk
            min_events: Minimum dividend events
            max_p_value: Maximum p-value
            min_gap_ratio: Minimum average gap ratio (> 1.0 means over-drops)
            
        Returns:
            DataFrame with qualifying tickers
        """
        summary = self.summarize_all(gaps_df)
        
        candidates = summary[
            (summary["n_events"] >= min_events) &
            (summary["p_value"].notna()) &
            (summary["p_value"] <= max_p_value) &
            (summary["avg_gap_ratio"] >= min_gap_ratio)
        ].copy()
        
        # Score over-droppers differently
        candidates["opportunity_score"] = (
            (candidates["avg_gap_ratio"] - 1) *
            (1 - candidates["p_value"]) *
            candidates["n_events"] / 52
        )
        
        return candidates.sort_values("opportunity_score", ascending=False)
