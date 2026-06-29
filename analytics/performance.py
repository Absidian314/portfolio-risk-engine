import pandas as pd
import numpy as np

class PerformanceAnalytics:
    """
    Computes absolute and relative performance metrics for a given portfolio.
    """
    def __init__(self, portfolio):
        """
        Injects the Portfolio object to access its state and data.
        """
        self.portfolio = portfolio
        self.returns = self.portfolio.portfolio_returns
        
        if self.returns is None or self.returns.empty:
            raise ValueError("Portfolio returns must be calculated before running performance analytics.")

    def get_total_return(self) -> float:
        """Calculates the absolute total return over the entire period."""
        cumulative_growth = self.portfolio.get_cumulative_growth()
        beginning_value = cumulative_growth.iloc[0]
        ending_value = cumulative_growth.iloc[-1]
        
        return (ending_value / beginning_value) - 1

    def get_cagr(self, trading_days: int = 252) -> float:
        """
        Calculates the Compound Annual Growth Rate (CAGR).
        """
        total_return = self.get_total_return()
        # Calculate the number of years based on trading days
        num_days = len(self.returns)
        years = num_days / trading_days
        
        cagr = (1 + total_return) ** (1 / years) - 1
        return cagr

    def get_rolling_returns(self, window: int = 252) -> pd.Series:
        """
        Calculates the rolling cumulative return over a specified window (default 1 year).
        """
        # (1 + r).cumprod() inside a rolling window
        rolling_returns = (1 + self.returns).rolling(window=window).apply(np.prod, raw=True) - 1
        return rolling_returns.dropna()