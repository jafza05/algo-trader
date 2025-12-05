"""
Anomaly report generation.

Generates human-readable reports from scan results.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from ..storage import Database


class AnomalyReport:
    """
    Generate formatted reports from anomaly scan results.
    
    Outputs:
    - Console (rich formatted)
    - Markdown file
    - CSV export
    """
    
    def __init__(
        self,
        database: Optional[Database] = None,
        output_dir: Optional[str] = None,
    ):
        self.database = database or Database()
        self.output_dir = Path(output_dir or os.getenv("DATA_DIR", "data")) / "reports"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.console = Console()
    
    def generate_console_report(
        self,
        anomalies_df: pd.DataFrame,
        title: str = "Anomaly Scan Results",
    ) -> None:
        """
        Print formatted report to console.
        
        Args:
            anomalies_df: DataFrame with anomaly scan results
            title: Report title
        """
        self.console.print()
        self.console.print(Panel.fit(f"[bold blue]{title}[/bold blue]"))
        self.console.print(f"[dim]Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}[/dim]")
        self.console.print()
        
        if anomalies_df.empty:
            self.console.print("[yellow]No anomalies detected[/yellow]")
            return
        
        # Summary statistics
        self.console.print("[bold]Summary[/bold]")
        self.console.print(f"  Total anomalies: {len(anomalies_df)}")
        self.console.print(f"  Unique tickers: {anomalies_df['ticker'].nunique()}")
        self.console.print()
        
        # Group by anomaly type
        for anomaly_type in anomalies_df["anomaly_type"].unique():
            type_df = anomalies_df[anomalies_df["anomaly_type"] == anomaly_type]
            
            table = Table(title=f"{anomaly_type.replace('_', ' ').title()} ({len(type_df)} found)")
            
            table.add_column("Ticker", style="cyan")
            table.add_column("Metric", style="white")
            table.add_column("Value", justify="right", style="green")
            table.add_column("Expected", justify="right", style="dim")
            table.add_column("P-Value", justify="right", style="yellow")
            table.add_column("Events", justify="right")
            table.add_column("Details", style="dim")
            
            # Sort by significance
            type_df = type_df.sort_values("significance")
            
            for _, row in type_df.head(10).iterrows():  # Top 10 per type
                table.add_row(
                    row["ticker"],
                    row["metric_name"],
                    f"{row['metric_value']:.4f}",
                    f"{row['expected_value']:.4f}",
                    f"{row['significance']:.4f}",
                    str(row.get("n_events", "N/A")),
                    str(row.get("details", ""))[:50],
                )
            
            self.console.print(table)
            self.console.print()
    
    def generate_markdown_report(
        self,
        anomalies_df: pd.DataFrame,
        gaps_df: Optional[pd.DataFrame] = None,
        filename: Optional[str] = None,
    ) -> str:
        """
        Generate markdown report file.
        
        Args:
            anomalies_df: DataFrame with anomaly scan results
            gaps_df: Optional DataFrame with underlying gap data
            filename: Output filename (default: anomaly_report_YYYYMMDD.md)
            
        Returns:
            Path to generated report
        """
        if filename is None:
            filename = f"anomaly_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        
        filepath = self.output_dir / filename
        
        lines = [
            f"# Anomaly Scan Report",
            f"",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"",
            f"---",
            f"",
            f"## Summary",
            f"",
        ]
        
        if anomalies_df.empty:
            lines.append("No anomalies detected.")
        else:
            lines.extend([
                f"- **Total Anomalies:** {len(anomalies_df)}",
                f"- **Unique Tickers:** {anomalies_df['ticker'].nunique()}",
                f"- **Anomaly Types:** {', '.join(anomalies_df['anomaly_type'].unique())}",
                f"",
            ])
            
            # Detailed sections by type
            for anomaly_type in anomalies_df["anomaly_type"].unique():
                type_df = anomalies_df[anomalies_df["anomaly_type"] == anomaly_type]
                type_df = type_df.sort_values("significance")
                
                lines.extend([
                    f"## {anomaly_type.replace('_', ' ').title()}",
                    f"",
                    f"Found {len(type_df)} tickers with this anomaly pattern.",
                    f"",
                    f"| Ticker | Value | Expected | P-Value | Events | Details |",
                    f"|--------|-------|----------|---------|--------|---------|",
                ])
                
                for _, row in type_df.iterrows():
                    lines.append(
                        f"| {row['ticker']} | {row['metric_value']:.4f} | "
                        f"{row['expected_value']:.4f} | {row['significance']:.4f} | "
                        f"{row.get('n_events', 'N/A')} | {row.get('details', '')[:40]} |"
                    )
                
                lines.extend(["", ""])
        
        # Add interpretation guide
        lines.extend([
            "---",
            "",
            "## Interpretation Guide",
            "",
            "### Under Droppers",
            "Tickers where the ex-date gap is consistently **less** than the dividend amount.",
            "- `gap_vs_dividend_ratio < 1.0` means the stock drops less than expected",
            "- Potential dividend capture opportunity: buy before ex-date, sell after",
            "- **Caution:** Factor in transaction costs, taxes, and bid-ask spreads",
            "",
            "### Over Droppers",
            "Tickers where the ex-date gap is consistently **more** than the dividend amount.",
            "- `gap_vs_dividend_ratio > 1.0` means the stock drops more than expected",
            "- Potential opportunity: buy on ex-date if it tends to recover",
            "",
            "### High Volatility",
            "Tickers with inconsistent gap behavior (high standard deviation).",
            "- Not reliable for systematic strategies",
            "- May indicate other factors dominating price action",
            "",
            "### Intraday Recovery",
            "Tickers that tend to recover during the trading day after gapping down.",
            "- Could enhance dividend capture by waiting to sell until market close",
            "",
            "---",
            "",
            "## Methodology",
            "",
            "- **Gap Ratio:** (Close_prev - Open_ex) / Dividend",
            "- **Significance:** One-sample t-test against expected value",
            "- **Minimum Events:** Only tickers with 20+ dividend events included",
            "",
            "*This report is for informational purposes only. Not financial advice.*",
        ])
        
        with open(filepath, "w") as f:
            f.write("\n".join(lines))
        
        return str(filepath)
    
    def export_csv(
        self,
        anomalies_df: pd.DataFrame,
        filename: Optional[str] = None,
    ) -> str:
        """
        Export anomalies to CSV.
        
        Args:
            anomalies_df: DataFrame with anomalies
            filename: Output filename
            
        Returns:
            Path to CSV file
        """
        if filename is None:
            filename = f"anomalies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        filepath = self.output_dir / filename
        anomalies_df.to_csv(filepath, index=False)
        
        return str(filepath)
    
    def generate_full_report(
        self,
        anomalies_df: pd.DataFrame,
        gaps_df: Optional[pd.DataFrame] = None,
        to_console: bool = True,
        to_markdown: bool = True,
        to_csv: bool = True,
    ) -> dict:
        """
        Generate all report formats.
        
        Args:
            anomalies_df: DataFrame with anomalies
            gaps_df: Optional underlying gap data
            to_console: Print to console
            to_markdown: Generate markdown file
            to_csv: Generate CSV file
            
        Returns:
            Dict with paths to generated files
        """
        result = {"timestamp": datetime.now().isoformat()}
        
        if to_console:
            self.generate_console_report(anomalies_df)
        
        if to_markdown:
            result["markdown"] = self.generate_markdown_report(anomalies_df, gaps_df)
        
        if to_csv:
            result["csv"] = self.export_csv(anomalies_df)
        
        return result
