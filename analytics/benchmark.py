import pandas as pd
import numpy as np
from data_loader import MarketDataLoader

class BenchmarkAnalytics:
    """
    Compares portfolio performance against a market benchmark (e.g., S&P 500).
    """
    def __init__(self, portfolio, benchmark_ticker: str = 'SPY', risk_free_rate: float = 0.04):
        self.portfolio = portfolio
        self.benchmark_ticker = benchmark_ticker
        self.risk_free_rate = risk_free_rate
        
        if self.portfolio.returns_data is None:
            raise ValueError("Portfolio must ingest data before benchmark comparison.")
            
        # 1. Fetch benchmark data for the exact same date range
        start_date = self.portfolio.price_data.index.min().strftime('%Y-%m-%d')
        end_date = self.portfolio.price_data.index.max().strftime('%Y-%m-%d')
        
        loader = MarketDataLoader([self.benchmark_ticker], start_date, end_date)
        bench_prices = loader.fetch_data()
        self.benchmark_returns = bench_prices.pct_change().dropna()
        
        # 2. Align dates perfectly (Inner Join)
        # This is critical to ensure we are comparing exact same trading days
        aligned_data = pd.concat([self.portfolio.portfolio_returns, self.benchmark_returns], axis=1, join='inner')
        aligned_data.columns = ['Portfolio', 'Benchmark']
        
        self.port_ret = aligned_data['Portfolio']
        self.bench_ret = aligned_data['Benchmark']

    def get_beta(self) -> float:
        """Calculates the Beta of the portfolio relative to the benchmark."""
        covariance = self.port_ret.cov(self.bench_ret)
        benchmark_variance = self.bench_ret.var()
        return covariance / benchmark_variance

    def get_alpha(self, annualized_port_return: float, trading_days: int = 252) -> float:
        """Calculates the annualized Alpha based on the Capital Asset Pricing Model (CAPM)."""
        beta = self.get_beta()
        
        # Annualize benchmark return
        cum_bench_ret = (1 + self.bench_ret).prod() - 1
        years = len(self.bench_ret) / trading_days
        ann_bench_ret = (1 + cum_bench_ret) ** (1 / years) - 1
        
        # CAPM Expected Return = Rf + Beta * (Rm - Rf)
        expected_return = self.risk_free_rate + beta * (ann_bench_ret - self.risk_free_rate)
        
        # Alpha is actual return minus expected return
        return annualized_port_return - expected_return

    def get_tracking_error(self, trading_days: int = 252) -> float:
        """Calculates the annualized Tracking Error."""
        active_returns = self.port_ret - self.bench_ret
        return active_returns.std() * np.sqrt(trading_days)

    def get_information_ratio(self, annualized_port_return: float, trading_days: int = 252) -> float:
        """Calculates the Information Ratio."""
        tracking_error = self.get_tracking_error(trading_days)
        if tracking_error == 0:
            return 0.0
            
        cum_bench_ret = (1 + self.bench_ret).prod() - 1
        years = len(self.bench_ret) / trading_days
        ann_bench_ret = (1 + cum_bench_ret) ** (1 / years) - 1
        
        active_return = annualized_port_return - ann_bench_ret
        return active_return / tracking_error