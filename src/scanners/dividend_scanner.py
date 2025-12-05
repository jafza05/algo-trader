"""
Dividend anomaly scanner.

Scans for statistical anomalies in ex-dividend date price behavior.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from scipy import stats

from .base_scanner import BaseScanner
from ..collectors import DividendCollector, PriceCollector
from ..metrics import DividendMetrics
from ..storage import Database

logger = logging.getLogger(__name__)


class DividendScanner(BaseScanner):
    """
    Scanner for dividend-related anomalies.
    
    Looks for:
    - Consistent under-droppers (gap < dividend)
    - Consistent over-droppers (gap > dividend)
    - High volatility around ex-dates
    - Unusual intraday recovery patterns
    """
    
    def __init__(
        self,
        database: Optional[Database] = None,
        min_events: int = 20,
        significance_level: float = 0.05,
    ):
        super().__init__(name="dividend_scanner")
        
        self.database = database or Database()
        self.min_events = min_events
        self.significance_level = significance_level
        
        self.dividend_collector = DividendCollector()
        self.price_collector = PriceCollector()
        self.metrics = DividendMetrics(
            dividend_collector=self.dividend_collector,
            price_collector=self.price_collector,
        )
    
    def get_description(self) -> str:
        return (
            "Scans for statistical anomalies in ex-dividend date price behavior. "
            "Identifies tickers that consistently under-drop or over-drop relative "
            "to their dividend amount, with statistical significance testing."
        )
    
    def scan(
        self,
        tickers: Optional[list[str]] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Scan for dividend anomalies.
        
        Args:
            tickers: List of tickers to scan (uses stored data if None)
            start_date: Start of analysis period
            end_date: End of analysis period
            use_cache: If True, use cached gap data from database
            
        Returns:
            DataFrame with detected anomalies
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=730)
        
        # Get gap data
        if use_cache:
            gaps_df = self.database.get_dividend_gaps(min_events=self.min_events)
            if gaps_df.empty and tickers:
                logger.info("No cached data, calculating fresh metrics")
                gaps_df = self._calculate_fresh_gaps(tickers, start_date, end_date)
        else:
            if tickers is None:
                raise ValueError("Must provide tickers when use_cache=False")
            gaps_df = self._calculate_fresh_gaps(tickers, start_date, end_date)
        
        if gaps_df.empty:
            return pd.DataFrame()
        
        # Find anomalies
        anomalies = []
        
        # 1. Under-droppers
        under_droppers = self._find_under_droppers(gaps_df)
        anomalies.extend(under_droppers)
        
        # 2. Over-droppers
        over_droppers = self._find_over_droppers(gaps_df)
        anomalies.extend(over_droppers)
        
        # 3. High volatility (inconsistent behavior)
        high_vol = self._find_high_volatility(gaps_df)
        anomalies.extend(high_vol)
        
        # 4. Strong intraday recovery
        recovery = self._find_intraday_recovery(gaps_df)
        anomalies.extend(recovery)
        
        if not anomalies:
            return pd.DataFrame()
        
        result = pd.DataFrame(anomalies)
        
        # Save anomalies to database
        for _, row in result.iterrows():
            self.database.save_anomaly(
                anomaly_type=row["anomaly_type"],
                ticker=row["ticker"],
                metric_name=row["metric_name"],
                metric_value=row["metric_value"],
                expected_value=row["expected_value"],
                significance=row["significance"],
                details=row.get("details"),
            )
        
        return result
    
    def _calculate_fresh_gaps(
        self,
        tickers: list[str],
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Calculate gap metrics from scratch and save to database."""
        gaps_df = self.metrics.calculate_gap_metrics_bulk(
            tickers, start_date, end_date
        )
        
        if not gaps_df.empty:
            self.database.save_dividend_gaps(gaps_df)
        
        return gaps_df
    
    def _find_under_droppers(self, gaps_df: pd.DataFrame) -> list[dict]:
        """Find tickers that consistently under-drop."""
        anomalies = []
        
        for ticker in gaps_df["ticker"].unique():
            ticker_data = gaps_df[gaps_df["ticker"] == ticker]
            
            if len(ticker_data) < self.min_events:
                continue
            
            gap_ratios = ticker_data["gap_vs_dividend"].dropna()
            
            if len(gap_ratios) < self.min_events:
                continue
            
            mean_ratio = gap_ratios.mean()
            
            # Test if significantly less than 1.0
            t_stat, p_value = stats.ttest_1samp(gap_ratios, 1.0)
            
            if mean_ratio < 1.0 and p_value < self.significance_level and t_stat < 0:
                anomalies.append({
                    "ticker": ticker,
                    "anomaly_type": "under_dropper",
                    "metric_name": "gap_vs_dividend_ratio",
                    "metric_value": mean_ratio,
                    "expected_value": 1.0,
                    "deviation": mean_ratio - 1.0,
                    "significance": p_value,
                    "n_events": len(gap_ratios),
                    "details": f"Drops {(1-mean_ratio)*100:.1f}% less than dividend on average",
                })
        
        return anomalies
    
    def _find_over_droppers(self, gaps_df: pd.DataFrame) -> list[dict]:
        """Find tickers that consistently over-drop."""
        anomalies = []
        
        for ticker in gaps_df["ticker"].unique():
            ticker_data = gaps_df[gaps_df["ticker"] == ticker]
            
            if len(ticker_data) < self.min_events:
                continue
            
            gap_ratios = ticker_data["gap_vs_dividend"].dropna()
            
            if len(gap_ratios) < self.min_events:
                continue
            
            mean_ratio = gap_ratios.mean()
            
            # Test if significantly greater than 1.0
            t_stat, p_value = stats.ttest_1samp(gap_ratios, 1.0)
            
            if mean_ratio > 1.0 and p_value < self.significance_level and t_stat > 0:
                anomalies.append({
                    "ticker": ticker,
                    "anomaly_type": "over_dropper",
                    "metric_name": "gap_vs_dividend_ratio",
                    "metric_value": mean_ratio,
                    "expected_value": 1.0,
                    "deviation": mean_ratio - 1.0,
                    "significance": p_value,
                    "n_events": len(gap_ratios),
                    "details": f"Drops {(mean_ratio-1)*100:.1f}% more than dividend on average",
                })
        
        return anomalies
    
    def _find_high_volatility(self, gaps_df: pd.DataFrame) -> list[dict]:
        """Find tickers with unusually high gap volatility."""
        anomalies = []
        
        # Calculate overall volatility distribution
        all_stds = []
        for ticker in gaps_df["ticker"].unique():
            ticker_data = gaps_df[gaps_df["ticker"] == ticker]
            gap_ratios = ticker_data["gap_vs_dividend"].dropna()
            if len(gap_ratios) >= self.min_events:
                all_stds.append(gap_ratios.std())
        
        if not all_stds:
            return anomalies
        
        # High vol threshold: top 10% or > 2 std from mean
        std_threshold = max(
            pd.Series(all_stds).quantile(0.90),
            pd.Series(all_stds).mean() + 2 * pd.Series(all_stds).std()
        )
        
        for ticker in gaps_df["ticker"].unique():
            ticker_data = gaps_df[gaps_df["ticker"] == ticker]
            gap_ratios = ticker_data["gap_vs_dividend"].dropna()
            
            if len(gap_ratios) < self.min_events:
                continue
            
            std_ratio = gap_ratios.std()
            
            if std_ratio > std_threshold:
                anomalies.append({
                    "ticker": ticker,
                    "anomaly_type": "high_volatility",
                    "metric_name": "gap_ratio_std",
                    "metric_value": std_ratio,
                    "expected_value": pd.Series(all_stds).mean(),
                    "deviation": std_ratio - pd.Series(all_stds).mean(),
                    "significance": (std_ratio - pd.Series(all_stds).mean()) / pd.Series(all_stds).std(),
                    "n_events": len(gap_ratios),
                    "details": f"Gap behavior is highly inconsistent (std={std_ratio:.3f})",
                })
        
        return anomalies
    
    def _find_intraday_recovery(self, gaps_df: pd.DataFrame) -> list[dict]:
        """Find tickers with strong intraday recovery after gap down."""
        anomalies = []
        
        for ticker in gaps_df["ticker"].unique():
            ticker_data = gaps_df[gaps_df["ticker"] == ticker]
            
            if len(ticker_data) < self.min_events:
                continue
            
            # Calculate recovery ratio: intraday_return / (-overnight_return)
            # Positive means it recovers some of the gap
            valid_data = ticker_data[
                (ticker_data["overnight_return"].notna()) &
                (ticker_data["intraday_return"].notna()) &
                (ticker_data["overnight_return"] < 0)  # Only gaps down
            ]
            
            if len(valid_data) < self.min_events:
                continue
            
            recovery_ratios = (
                valid_data["intraday_return"] / 
                (-valid_data["overnight_return"])
            )
            
            mean_recovery = recovery_ratios.mean()
            
            # Test if significantly positive (consistent recovery)
            t_stat, p_value = stats.ttest_1samp(recovery_ratios, 0)
            
            if mean_recovery > 0.1 and p_value < self.significance_level:
                anomalies.append({
                    "ticker": ticker,
                    "anomaly_type": "intraday_recovery",
                    "metric_name": "recovery_ratio",
                    "metric_value": mean_recovery,
                    "expected_value": 0.0,
                    "deviation": mean_recovery,
                    "significance": p_value,
                    "n_events": len(valid_data),
                    "details": f"Recovers {mean_recovery*100:.1f}% of gap during trading day",
                })
        
        return anomalies
    
    def collect_and_scan(
        self,
        tickers: list[str],
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Convenience method to collect fresh data and scan in one step.
        
        Args:
            tickers: List of tickers to analyze
            start_date: Start date
            end_date: End date
            
        Returns:
            DataFrame with anomalies
        """
        return self.scan(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            use_cache=False,
        )
