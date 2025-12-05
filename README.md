# Dividend Anomaly Discovery Engine

A data-first system for discovering statistical anomalies in dividend-paying securities, with a focus on weekly dividend ETFs and options market inefficiencies.

## Philosophy

This system is **discovery-first, strategy-second**. It doesn't assume any particular trading strategy will work. Instead, it:

1. Collects comprehensive data (dividends, prices, options)
2. Measures everything (gap metrics, IV surfaces, correlations)
3. Surfaces statistical anomalies without bias
4. Lets you investigate and decide what's exploitable

## Features

- **Dividend Gap Analysis**: Measures actual price drop vs dividend amount across ex-dates
- **Options Surface Scanning**: Identifies IV anomalies across strikes/expirations
- **Cross-Asset Analysis**: Tracks divergences between related securities
- **Weekly Dividend Focus**: Optimized for high-frequency dividend payers (52+ events/year)

## Supported Data Sources

| Source | Data Type | Cost |
|--------|-----------|------|
| yfinance | Prices, dividends | Free |
| Alpaca | Prices, options (Feb 2024+) | Free tier available |
| Web scraping | Dividend calendars | Free |

## Installation

```bash
# Clone the repo
git clone https://github.com/jafza05/algo-trader.git
cd algo-trader

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template and add your API keys
cp .env.example .env
# Edit .env with your Alpaca API keys (optional for Phase 1)
```

## Quick Start

```bash
# 1. Collect dividend and price data for weekly payers
python scripts/run_collection.py

# 2. Run anomaly scan
python scripts/run_scan.py

# 3. View results
# Results are saved to data/reports/ and printed to console
```

## Project Structure

```
algo-trader/
├── config/
│   └── universe.yaml          # Ticker universe configuration
├── src/
│   ├── collectors/            # Data collection modules
│   │   ├── dividends.py       # Dividend calendar collection
│   │   ├── prices.py          # Price data collection
│   │   └── options.py         # Options chain collection
│   ├── storage/
│   │   └── database.py        # SQLite storage layer
│   ├── metrics/
│   │   ├── dividend_metrics.py    # Gap calculations
│   │   └── options_metrics.py     # IV surface analysis
│   ├── scanners/
│   │   ├── base_scanner.py        # Scanner interface
│   │   └── dividend_scanner.py    # Dividend anomaly detection
│   └── reports/
│       └── anomaly_report.py      # Report generation
├── scripts/
│   ├── run_collection.py      # Data collection script
│   └── run_scan.py            # Anomaly scanning script
├── notebooks/
│   └── exploration.ipynb      # Interactive analysis
└── data/                      # Created at runtime
    ├── db/                    # SQLite database
    └── reports/               # Generated reports
```

## Configuration

Edit `config/universe.yaml` to customize:

- Which tickers to track
- Date ranges for historical data
- Anomaly detection thresholds

## Roadmap

- [x] Phase 1: Dividend data collection + gap analysis
- [ ] Phase 2: Options chain integration (Alpaca)
- [ ] Phase 3: Cross-asset analysis + automated reports
- [ ] Phase 4: Strategy backtesting framework
- [ ] Phase 5: Alpaca execution integration

## License

MIT
