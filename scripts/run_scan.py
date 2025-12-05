#!/usr/bin/env python3
"""
Anomaly scanning script.

Runs the dividend anomaly scanner and generates reports.
Run this after collecting data with run_collection.py.

Usage:
    python scripts/run_scan.py
    python scripts/run_scan.py --fresh --tickers NVDW TSLW  # Collect and scan
    python scripts/run_scan.py --min-events 10  # Lower threshold
"""

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.scanners import DividendScanner
from src.reports import AnomalyReport
from src.storage import Database
from src.metrics import DividendMetrics
from src.collectors import DividendCollector, PriceCollector

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_universe(config_path: str = "config/universe.yaml") -> dict:
    """Load ticker universe from config."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_weekly_payers(universe: dict) -> list[str]:
    """Get all weekly dividend payers from universe."""
    weekly_categories = [
        "roundhill_weeklypay",
        "roundhill_0dte",
        "yieldmax",
        "graniteshares",
        "defiance",
        "sofi",
        "crypto_weekly",
    ]
    
    tickers = []
    for cat in weekly_categories:
        tickers.extend(universe.get("universe", {}).get(cat, []))
    
    return list(set(tickers))


def main():
    parser = argparse.ArgumentParser(description="Run anomaly scan")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Collect fresh data before scanning (don't use cache)"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        help="Specific tickers to scan"
    )
    parser.add_argument(
        "--min-events",
        type=int,
        default=20,
        help="Minimum dividend events required (default: 20)"
    )
    parser.add_argument(
        "--significance",
        type=float,
        default=0.05,
        help="Significance level for anomaly detection (default: 0.05)"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=730,
        help="Days of history to analyze (default: 730)"
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip report generation"
    )
    parser.add_argument(
        "--console-only",
        action="store_true",
        help="Only print to console, don't save files"
    )
    
    args = parser.parse_args()
    
    # Load environment
    load_dotenv()
    
    # Load universe
    universe = load_universe()
    
    # Determine tickers
    if args.tickers:
        tickers = args.tickers
    else:
        tickers = get_weekly_payers(universe)
    
    logger.info(f"Scanning {len(tickers)} tickers")
    
    # Setup
    db = Database()
    scanner = DividendScanner(
        database=db,
        min_events=args.min_events,
        significance_level=args.significance,
    )
    
    # Setup date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=args.days)
    
    # Run scan
    if args.fresh:
        logger.info("Collecting fresh data and scanning...")
        anomalies = scanner.collect_and_scan(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
        )
    else:
        logger.info("Scanning cached data...")
        anomalies = scanner.scan(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            use_cache=True,
        )
    
    # Generate report
    if not args.no_report:
        report = AnomalyReport(database=db)
        
        if args.console_only:
            report.generate_console_report(anomalies)
        else:
            result = report.generate_full_report(
                anomalies,
                to_console=True,
                to_markdown=True,
                to_csv=True,
            )
            
            if "markdown" in result:
                logger.info(f"Markdown report: {result['markdown']}")
            if "csv" in result:
                logger.info(f"CSV export: {result['csv']}")
    
    # Print scan summary
    summary = scanner.get_summary()
    logger.info(f"Scan complete: {summary['total_anomalies']} anomalies found "
                f"across {summary['unique_tickers']} tickers")
    
    if not anomalies.empty:
        logger.info("Anomaly types found:")
        for atype, count in summary["anomaly_types"].items():
            logger.info(f"  {atype}: {count}")


if __name__ == "__main__":
    main()
