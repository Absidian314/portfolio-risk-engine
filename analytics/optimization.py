import pandas as pd
import numpy as np
import logging

class PortfolioOptimization:
    """
    Performs Monte Carlo simulation to find optimal asset allocations 
    based on Modern Portfolio Theory (MPT).
    """
    def __init__(self, portfolio, risk_free_rate: float = 0.02):
        self.portfolio = portfolio
        self.risk_free_rate = risk_free_rate
        
        if self.portfolio.returns_data is None:
            raise ValueError("Portfolio must ingest data before optimization.")
            
        self.num_assets = len(self.portfolio.tickers)
        
        # Calculate mean historical daily returns and annualize them
        self.asset_returns = self.portfolio.returns_data.mean() * 252
        self.cov_matrix = self.portfolio.get_covariance_matrix(annualized=True)
        
        # Placeholder for simulation results
        self.sim_results_df = None

    def simulate_random_portfolios(self, num_portfolios: int = 10000) -> pd.DataFrame:
        """
        Executes a highly efficient, vectorized Monte Carlo simulation 
        of random asset allocations.
        """
        logging.info(f"Simulating {num_portfolios} random portfolios via vectorized MPT engine...")
        
        # 1. Generate matrix of random weights: Shape (num_portfolios, num_assets)
        random_matrix = np.random.random((num_portfolios, self.num_assets))
        # Normalize rows so each portfolio's weights sum to exactly 1.0
        weights_matrix = random_matrix / random_matrix.sum(axis=1)[:, np.newaxis]
        
        # 2. Vectorized Portfolio Returns calculation: Shape (num_portfolios,)
        portfolio_returns = np.dot(weights_matrix, self.asset_returns)
        
        # 3. Vectorized Portfolio Volatility calculation
        # Math: sqrt( diag( W * Cov * W^T ) )
        portfolio_volatilities = np.zeros(num_portfolios)
        for i in range(num_portfolios):
            w = weights_matrix[i]
            portfolio_volatilities[i] = np.sqrt(np.dot(w.T, np.dot(self.cov_matrix, w)))
            
        # 4. Calculate Sharpe Ratios
        sharpe_ratios = (portfolio_returns - self.risk_free_rate) / portfolio_volatilities
        
        # 5. Consolidate results into a production-clean DataFrame
        columns = [f"{ticker}_weight" for ticker in self.portfolio.tickers]
        results_data = np.hstack((weights_matrix, 
                                  portfolio_returns.reshape(-1, 1), 
                                  portfolio_volatilities.reshape(-1, 1), 
                                  sharpe_ratios.reshape(-1, 1)))
        
        self.sim_results_df = pd.DataFrame(
            results_data, 
            columns=columns + ['Return', 'Volatility', 'Sharpe_Ratio']
        )
        
        logging.info("Simulation complete.")
        return self.sim_results_df

    def get_max_sharpe_portfolio(self) -> pd.Series:
        """Extracts the allocation weights that maximize the Sharpe Ratio."""
        if self.sim_results_df is None:
            self.simulate_random_portfolios()
        idx = self.sim_results_df['Sharpe_Ratio'].idxmax()
        return self.sim_results_df.iloc[idx]

    def get_min_variance_portfolio(self) -> pd.Series:
        """Extracts the allocation weights that minimize overall Volatility."""
        if self.sim_results_df is None:
            self.simulate_random_portfolios()
        idx = self.sim_results_df['Volatility'].idxmin()
        return self.sim_results_df.iloc[idx]