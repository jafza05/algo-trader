#!/usr/bin/env python3
"""
Data collection script.

Collects dividend and price data for all tickers in the universe.
Run this before running the scan.

Usage:
    python scripts/run_collection.py
    python scripts/run_collection.py --category weekly  # Only weekly payers
    python scripts/run_collection.py --tickers NVDW TSLW QDTE  # Specific tickers
"""

import argparse
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.collectors import DividendCollector, PriceCollector
from src.storage import Database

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


def get_tickers_by_category(universe: dict, category: str = None) -> list[str]:
    """Get tickers, optionally filtered by category."""
    all_tickers = []
    
    if category:
        # Get specific category
        categories = universe.get("universe", {})
        if category in categories:
            return categories[category]
        else:
            logger.warning(f"Category '{category}' not found. Available: {list(categories.keys())}")
            return []
    
    # Get all tickers
    for cat_tickers in universe.get("universe", {}).values():
        all_tickers.extend(cat_tickers)
    
    return list(set(all_tickers))


def main():
    parser = argparse.ArgumentParser(description="Collect dividend and price data")
    parser.add_argument(
        "--category",
        type=str,
        help="Only collect for specific category (e.g., 'roundhill_weeklypay')"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        help="Specific tickers to collect (overrides category)"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=730,
        help="Number of days of history to collect (default: 730)"
    )
    parser.add_argument(
        "--skip-dividends",
        action="store_true",
        help="Skip dividend collection"
    )
    parser.add_argument(
        "--skip-prices",
        action="store_true",
        help="Skip price collection"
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
        tickers = get_tickers_by_category(universe, args.category)
    
    if not tickers:
        logger.error("No tickers to collect")
        return
    
    logger.info(f"Collecting data for {len(tickers)} tickers")
    
    # Setup date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=args.days)
    
    # Initialize collectors and database
    db = Database()
    dividend_collector = DividendCollector()
    price_collector = PriceCollector()
    
    # Collect dividends
    if not args.skip_dividends:
        logger.info("Collecting dividend data...")
        dividends = dividend_collector.get_dividends_bulk(
            tickers, start_date, end_date
        )
        
        if not dividends.empty:
            rows = db.save_dividends(dividends)
            logger.info(f"Saved {rows} dividend records")
        else:
            logger.warning("No dividend data collected")
    
    # Collect prices
    if not args.skip_prices:
        logger.info("Collecting price data...")
        prices = price_collector.get_prices_bulk(
            tickers, start_date, end_date
        )
        
        total_rows = 0
        for ticker, df in prices.items():
            rows = db.save_prices(df, ticker)
            total_rows += rows
        
        logger.info(f"Saved {total_rows} price records for {len(prices)} tickers")
    
    # Print summary
    stats = db.get_summary_stats()
    logger.info("Database summary:")
    logger.info(f"  Dividends: {stats['dividends']['total_rows']} rows, "
                f"{stats['dividends']['unique_tickers']} tickers")
    logger.info(f"  Prices: {stats['prices']['total_rows']} rows, "
                f"{stats['prices']['unique_tickers']} tickers")
    
    logger.info("Collection complete!")


if __name__ == "__main__":
    main()
