# Portfolio Risk & Performance Analytics Platform

A production-quality quantitative finance engine built for institutional-grade portfolio analytics. This platform enables users to perform historical performance analysis, risk modeling, and MPT-based portfolio optimization.

## Core Capabilities
- **Performance Analytics:** Computes CAGR, rolling returns, and growth metrics to evaluate investment health.
- **Risk Management:** Quantifies exposure using Volatility, Sharpe/Sortino Ratios, Maximum Drawdown, and Value at Risk (VaR).
- **MPT Optimization:** Uses a vectorized Monte Carlo engine to map the Efficient Frontier and identify Maximum Sharpe and Minimum Variance portfolios.
- **Benchmark Analysis:** Calculates Alpha, Beta, and Tracking Error relative to the S&P 500 (SPY).

## Project Structure
```text
portfolio-risk-platform/
├── app.py                  # Streamlit Dashboard UI
├── data_loader.py          # yfinance ingestion pipeline
├── portfolio.py            # Core Portfolio engine
├── analytics/              # Quantitative math modules
│   ├── __init__.py         # Package declaration
│   ├── performance.py      # CAGR & Returns
│   ├── risk.py             # Volatility, VaR, Sharpe
│   ├── optimization.py     # MPT & Monte Carlo
│   └── benchmark.py        # Alpha/Beta analysis
└── visualization.py        # Plotly chart generation