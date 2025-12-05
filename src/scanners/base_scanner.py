"""
Base scanner interface.

All scanners inherit from this class to ensure consistent interface.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional

import pandas as pd


class BaseScanner(ABC):
    """
    Abstract base class for anomaly scanners.
    
    Scanners are designed to find statistical anomalies without
    presupposing any particular trading strategy.
    """
    
    def __init__(self, name: str):
        self.name = name
        self.last_scan_time: Optional[datetime] = None
        self.last_results: Optional[pd.DataFrame] = None
    
    @abstractmethod
    def scan(self, **kwargs) -> pd.DataFrame:
        """
        Run the scan and return anomalies.
        
        Returns:
            DataFrame with detected anomalies.
            Must include columns: ticker, anomaly_type, metric_name,
            metric_value, expected_value, deviation, significance
        """
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Return human-readable description of what this scanner looks for."""
        pass
    
    def run(self, **kwargs) -> pd.DataFrame:
        """
        Run scan with timing and caching.
        
        Returns:
            DataFrame with anomalies
        """
        self.last_scan_time = datetime.now()
        self.last_results = self.scan(**kwargs)
        return self.last_results
    
    def get_summary(self) -> dict:
        """Get summary of last scan results."""
        if self.last_results is None:
            return {
                "scanner": self.name,
                "status": "not_run",
            }
        
        return {
            "scanner": self.name,
            "scan_time": self.last_scan_time.isoformat() if self.last_scan_time else None,
            "total_anomalies": len(self.last_results),
            "unique_tickers": self.last_results["ticker"].nunique() if not self.last_results.empty else 0,
            "anomaly_types": self.last_results["anomaly_type"].value_counts().to_dict() if not self.last_results.empty else {},
        }
