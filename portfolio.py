import pandas as pd
import numpy as np
import logging

# Standardize logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class Portfolio:
    """
    Core Portfolio class representing a collection of financial assets and their allocations.
    """
    def __init__(self, tickers: list, weights: list, initial_investment: float = 100000.0):
        self._validate_inputs(tickers, weights)
        
        self.tickers = [str(t).strip().upper() for t in tickers]
        self.weights = np.array(weights)
        self.initial_investment = initial_investment
        
        # State variables to hold ingested data
        self.price_data = None
        self.returns_data = None
        self.portfolio_returns = None
        
    def _validate_inputs(self, tickers: list, weights: list):
        """Ensures weights sum to 100% and tickers are unique."""
        if len(tickers) != len(set(tickers)):
            raise ValueError("Duplicate tickers are not allowed.")
        if len(tickers) != len(weights):
            raise ValueError("Number of tickers must match the number of weights.")
        if not np.isclose(sum(weights), 1.0, rtol=1e-05, atol=1e-08):
            raise ValueError(f"Weights must sum to 1.0. Current sum: {sum(weights)}")

    def ingest_data(self, price_dataframe: pd.DataFrame):
        """
        Ingests historical adjusted close prices and calculates daily returns.
        """
        logging.info("Ingesting price data into Portfolio object...")
        self.price_data = price_dataframe
        # Calculate daily percentage returns, dropping the first NaN row
        self.returns_data = self.price_data.pct_change().dropna()
        self._calculate_portfolio_returns()
        logging.info("Portfolio returns calculated successfully.")

    def _calculate_portfolio_returns(self):
        """Calculates the daily weighted returns of the entire portfolio."""
        if self.returns_data is None:
            raise ValueError("Must ingest data before calculating portfolio returns.")
        
        # Matrix multiplication of daily returns and weights
        self.portfolio_returns = self.returns_data.dot(self.weights)

    def get_cumulative_growth(self) -> pd.Series:
        """Calculates the growth of the initial investment over time."""
        if self.portfolio_returns is None:
            raise ValueError("Portfolio returns have not been calculated.")
        
        cumulative_returns = (1 + self.portfolio_returns).cumprod()
        return cumulative_returns * self.initial_investment

    def get_covariance_matrix(self, annualized: bool = True, trading_days: int = 252) -> pd.DataFrame:
        """Returns the covariance matrix of the assets, annualized by default."""
        if self.returns_data is None:
            raise ValueError("No returns data available. Ingest data first.")
            
        cov_matrix = self.returns_data.cov()
        if annualized:
            return cov_matrix * trading_days
        return cov_matrix