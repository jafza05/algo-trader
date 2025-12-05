"""
Options metrics calculation module.

Calculates various options-related metrics:
- Implied volatility surface analysis
- Put-call parity deviations
- IV term structure
- Greeks analysis around ex-dates
"""

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from scipy import interpolate, stats

from ..collectors import OptionsCollector

logger = logging.getLogger(__name__)


class OptionsMetrics:
    """
    Calculate metrics from options data.
    
    Key analysis:
    - IV surface anomalies (strikes priced differently than neighbors)
    - Put-call parity deviations
    - Term structure analysis
    - Implied dividend extraction
    """
    
    def __init__(self, options_collector: Optional[OptionsCollector] = None):
        self.options_collector = options_collector or OptionsCollector()
    
    def calculate_iv_surface_metrics(
        self,
        ticker: str,
        reference_price: Optional[float] = None,
    ) -> dict:
        """
        Calculate metrics describing the IV surface shape.
        
        Args:
            ticker: Underlying symbol
            reference_price: Current price (fetched if not provided)
            
        Returns:
            Dict with surface metrics
        """
        chain = self.options_collector.get_current_chain(ticker)
        
        if chain.empty or "impliedvolatility" not in chain.columns:
            return {"ticker": ticker, "error": "No IV data available"}
        
        # Get reference price
        if reference_price is None:
            try:
                import yfinance as yf
                stock = yf.Ticker(ticker)
                reference_price = stock.info.get("regularMarketPrice") or stock.info.get("previousClose")
            except:
                return {"ticker": ticker, "error": "Could not get reference price"}
        
        if reference_price is None:
            return {"ticker": ticker, "error": "No reference price"}
        
        # Calculate moneyness
        chain["moneyness"] = chain["strike"] / reference_price
        
        # Filter to reasonable range
        chain = chain[(chain["moneyness"] >= 0.8) & (chain["moneyness"] <= 1.2)]
        chain = chain[chain["impliedvolatility"] > 0]
        
        if chain.empty:
            return {"ticker": ticker, "error": "No valid options in range"}
        
        metrics = {
            "ticker": ticker,
            "reference_price": reference_price,
            "n_options": len(chain),
            "n_expirations": chain["expiration"].nunique(),
        }
        
        # ATM IV (closest to moneyness = 1.0)
        atm_options = chain[
            (chain["moneyness"] >= 0.98) & (chain["moneyness"] <= 1.02)
        ]
        if not atm_options.empty:
            metrics["atm_iv"] = atm_options["impliedvolatility"].mean()
        else:
            metrics["atm_iv"] = chain["impliedvolatility"].median()
        
        # IV skew (25-delta put IV - 25-delta call IV equivalent)
        otm_puts = chain[(chain["type"] == "put") & (chain["moneyness"] < 0.95)]
        otm_calls = chain[(chain["type"] == "call") & (chain["moneyness"] > 1.05)]
        
        if not otm_puts.empty and not otm_calls.empty:
            metrics["iv_skew"] = otm_puts["impliedvolatility"].mean() - otm_calls["impliedvolatility"].mean()
        else:
            metrics["iv_skew"] = None
        
        # IV range
        metrics["iv_min"] = chain["impliedvolatility"].min()
        metrics["iv_max"] = chain["impliedvolatility"].max()
        metrics["iv_range"] = metrics["iv_max"] - metrics["iv_min"]
        
        # IV standard deviation (measure of surface roughness)
        metrics["iv_std"] = chain["impliedvolatility"].std()
        
        return metrics
    
    def find_iv_surface_anomalies(
        self,
        ticker: str,
        threshold: float = 0.05,
    ) -> pd.DataFrame:
        """
        Find strikes where IV deviates from fitted surface.
        
        Uses spline interpolation to fit smooth surface, then
        identifies strikes that deviate significantly.
        
        Args:
            ticker: Underlying symbol
            threshold: Minimum IV deviation to flag (absolute)
            
        Returns:
            DataFrame with anomalous strikes
        """
        chain = self.options_collector.get_current_chain(ticker)
        
        if chain.empty or "impliedvolatility" not in chain.columns:
            return pd.DataFrame()
        
        # Filter valid data
        chain = chain[chain["impliedvolatility"] > 0].copy()
        
        anomalies = []
        
        for exp in chain["expiration"].unique():
            for opt_type in ["call", "put"]:
                subset = chain[
                    (chain["expiration"] == exp) & 
                    (chain["type"] == opt_type)
                ].sort_values("strike").copy()
                
                if len(subset) < 7:  # Need enough points for fitting
                    continue
                
                strikes = subset["strike"].values
                ivs = subset["impliedvolatility"].values
                
                try:
                    # Fit cubic spline
                    spline = interpolate.UnivariateSpline(
                        strikes, ivs, k=3, s=len(strikes) * 0.01
                    )
                    fitted_iv = spline(strikes)
                    
                    # Calculate residuals
                    residuals = ivs - fitted_iv
                    
                    # Find anomalies
                    for i, (strike, iv, fitted, resid) in enumerate(
                        zip(strikes, ivs, fitted_iv, residuals)
                    ):
                        if abs(resid) > threshold:
                            row = subset.iloc[i]
                            anomalies.append({
                                "ticker": ticker,
                                "expiration": exp,
                                "type": opt_type,
                                "strike": strike,
                                "actual_iv": iv,
                                "fitted_iv": fitted,
                                "deviation": resid,
                                "deviation_pct": resid / fitted if fitted > 0 else None,
                                "bid": row.get("bid"),
                                "ask": row.get("ask"),
                                "volume": row.get("volume"),
                                "open_interest": row.get("openinterest"),
                            })
                except Exception as e:
                    logger.debug(f"Spline fitting failed for {ticker} {exp} {opt_type}: {e}")
                    continue
        
        if not anomalies:
            return pd.DataFrame()
        
        return pd.DataFrame(anomalies).sort_values("deviation", key=abs, ascending=False)
    
    def calculate_implied_dividend(
        self,
        ticker: str,
        known_dividend: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Extract implied dividends from options prices using put-call parity.
        
        C - P = S - K*e^(-rT) - PV(Dividends)
        
        Rearranging: PV(Div) = S - K*e^(-rT) - (C - P)
        
        Args:
            ticker: Underlying symbol
            known_dividend: If provided, compare implied vs known
            
        Returns:
            DataFrame with implied dividend by expiration
        """
        parity = self.options_collector.calculate_put_call_parity_deviation(ticker)
        
        if parity.empty:
            return pd.DataFrame()
        
        # The deviation from parity IS the implied dividend (roughly)
        # Negative deviation means options imply a dividend
        parity["implied_dividend"] = -parity["deviation"]
        parity["implied_dividend_yield"] = parity["implied_dividend"] / parity["spot"]
        
        # Annualize
        parity["implied_annual_yield"] = (
            parity["implied_dividend_yield"] * 365 / parity["days_to_exp"]
        )
        
        if known_dividend is not None:
            parity["known_dividend"] = known_dividend
            parity["dividend_diff"] = parity["implied_dividend"] - known_dividend
        
        return parity
    
    def analyze_term_structure(self, ticker: str) -> pd.DataFrame:
        """
        Analyze IV term structure (IV vs expiration).
        
        Args:
            ticker: Underlying symbol
            
        Returns:
            DataFrame with IV by expiration
        """
        chain = self.options_collector.get_current_chain(ticker)
        
        if chain.empty or "impliedvolatility" not in chain.columns:
            return pd.DataFrame()
        
        # Get ATM options for cleaner term structure
        try:
            import yfinance as yf
            stock = yf.Ticker(ticker)
            spot = stock.info.get("regularMarketPrice") or stock.info.get("previousClose")
        except:
            spot = None
        
        if spot is None:
            return pd.DataFrame()
        
        # Filter to near-ATM
        chain["moneyness"] = chain["strike"] / spot
        atm = chain[(chain["moneyness"] >= 0.97) & (chain["moneyness"] <= 1.03)]
        
        if atm.empty:
            return pd.DataFrame()
        
        # Calculate days to expiration
        atm["expiration_date"] = pd.to_datetime(atm["expiration"])
        atm["days_to_exp"] = (atm["expiration_date"] - datetime.now()).dt.days
        
        # Aggregate by expiration
        term_structure = atm.groupby("expiration").agg({
            "impliedvolatility": ["mean", "std", "count"],
            "days_to_exp": "first",
        }).reset_index()
        
        term_structure.columns = [
            "expiration", "atm_iv", "iv_std", "n_options", "days_to_exp"
        ]
        
        term_structure = term_structure.sort_values("days_to_exp")
        
        # Calculate term structure slope
        if len(term_structure) >= 2:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                term_structure["days_to_exp"],
                term_structure["atm_iv"]
            )
            term_structure["fitted_iv"] = intercept + slope * term_structure["days_to_exp"]
            term_structure.attrs["slope"] = slope
            term_structure.attrs["r_squared"] = r_value ** 2
        
        return term_structure
    
    def find_term_structure_anomalies(
        self,
        ticker: str,
        threshold: float = 0.03,
    ) -> pd.DataFrame:
        """
        Find expirations where IV deviates from term structure trend.
        
        Args:
            ticker: Underlying symbol
            threshold: Minimum deviation to flag
            
        Returns:
            DataFrame with anomalous expirations
        """
        term = self.analyze_term_structure(ticker)
        
        if term.empty or "fitted_iv" not in term.columns:
            return pd.DataFrame()
        
        term["deviation"] = term["atm_iv"] - term["fitted_iv"]
        
        anomalies = term[abs(term["deviation"]) > threshold].copy()
        anomalies["ticker"] = ticker
        anomalies["anomaly_type"] = np.where(
            anomalies["deviation"] > 0, "elevated", "depressed"
        )
        
        return anomalies
    
    def comprehensive_scan(self, ticker: str) -> dict:
        """
        Run all options analyses for a ticker.
        
        Args:
            ticker: Underlying symbol
            
        Returns:
            Dict with all analysis results
        """
        results = {
            "ticker": ticker,
            "timestamp": datetime.now().isoformat(),
        }
        
        # Surface metrics
        results["surface_metrics"] = self.calculate_iv_surface_metrics(ticker)
        
        # Surface anomalies
        surface_anomalies = self.find_iv_surface_anomalies(ticker)
        results["surface_anomalies"] = {
            "count": len(surface_anomalies),
            "data": surface_anomalies.to_dict("records") if not surface_anomalies.empty else [],
        }
        
        # Term structure
        term_structure = self.analyze_term_structure(ticker)
        results["term_structure"] = {
            "slope": term_structure.attrs.get("slope") if hasattr(term_structure, "attrs") else None,
            "r_squared": term_structure.attrs.get("r_squared") if hasattr(term_structure, "attrs") else None,
            "data": term_structure.to_dict("records") if not term_structure.empty else [],
        }
        
        # Term structure anomalies
        term_anomalies = self.find_term_structure_anomalies(ticker)
        results["term_anomalies"] = {
            "count": len(term_anomalies),
            "data": term_anomalies.to_dict("records") if not term_anomalies.empty else [],
        }
        
        # Implied dividends
        implied_div = self.calculate_implied_dividend(ticker)
        if not implied_div.empty:
            results["implied_dividend"] = {
                "avg_implied": implied_div["implied_dividend"].mean(),
                "avg_annual_yield": implied_div["implied_annual_yield"].mean(),
            }
        else:
            results["implied_dividend"] = None
        
        return results
