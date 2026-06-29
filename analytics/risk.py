import pandas as pd
import numpy as np

class RiskAnalytics:
    """
    Computes absolute and relative risk metrics for a given portfolio.
    """
    def __init__(self, portfolio, risk_free_rate: float = 0.02):
        """
        Injects the Portfolio object. 
        Default risk-free rate assumed at 2% (0.02) for baseline calculations.
        """
        self.portfolio = portfolio
        self.returns = self.portfolio.portfolio_returns
        self.risk_free_rate = risk_free_rate
        
        if self.returns is None or self.returns.empty:
            raise ValueError("Portfolio returns must be calculated before running risk analytics.")

    def get_annualized_volatility(self, trading_days: int = 252) -> float:
        """Calculates the annualized standard deviation of portfolio returns."""
        daily_volatility = self.returns.std()
        return daily_volatility * np.sqrt(trading_days)

    def get_sharpe_ratio(self, annualized_return: float) -> float:
        """
        Calculates the Sharpe Ratio. 
        Requires the annualized return from the PerformanceAnalytics module.
        """
        volatility = self.get_annualized_volatility()
        if volatility == 0:
            return 0.0
        return (annualized_return - self.risk_free_rate) / volatility

    def get_sortino_ratio(self, annualized_return: float, trading_days: int = 252) -> float:
        """
        Calculates the Sortino Ratio, which only penalizes downside volatility.
        """
        # Filter for negative returns only
        downside_returns = self.returns[self.returns < 0]
        downside_volatility = downside_returns.std() * np.sqrt(trading_days)
        
        if downside_volatility == 0:
            return np.inf
            
        return (annualized_return - self.risk_free_rate) / downside_volatility

    def get_max_drawdown(self) -> float:
        """
        Calculates the Maximum Drawdown (largest peak-to-trough drop).
        """
        cumulative_returns = (1 + self.returns).cumprod()
        running_max = cumulative_returns.cummax()
        drawdowns = (cumulative_returns / running_max) - 1
        return drawdowns.min()

    def get_historical_var(self, confidence_level: float = 0.95) -> float:
        """
        Calculates Historical Value at Risk (VaR).
        Returns the expected percentage loss at the given confidence interval.
        """
        return np.percentile(self.returns, (1 - confidence_level) * 100)

    def get_cvar(self, confidence_level: float = 0.95) -> float:
        """
        Calculates Conditional Value at Risk (Expected Shortfall).
        The average loss given that the loss has exceeded the VaR threshold.
        """
        var_threshold = self.get_historical_var(confidence_level)
        tail_losses = self.returns[self.returns <= var_threshold]
        return tail_losses.mean()