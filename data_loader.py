import yfinance as yf
import pandas as pd
import numpy as np
import logging

# Set up basic logging for production quality
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MarketDataLoader:
    """
    Production-grade data ingestion pipeline for historical market data.
    """
    def __init__(self, tickers: list, start_date: str, end_date: str):
        # Clean and standardize tickers
        self.tickers = [str(ticker).strip().upper() for ticker in tickers]
        self.start_date = start_date
        self.end_date = end_date
        
        # State variables to cache downloaded data
        self.raw_data = None
        self.adj_close = None

    def fetch_data(self) -> pd.DataFrame:
        """
        Downloads historical data, processes Adjusted Close prices, 
        and handles missing values via forward-filling.
        """
        logging.info(f"Fetching data for {len(self.tickers)} tickers from {self.start_date} to {self.end_date}...")
        
        try:
            # Removed group_by='ticker'. Default behavior is much more stable.
            data = yf.download(
                self.tickers, 
                start=self.start_date, 
                end=self.end_date, 
                progress=False
            )
            
            if data.empty:
                raise ValueError("Yahoo Finance returned empty data. Verify tickers and dates.")
                
            self.raw_data = data
            
            # Robust extraction: Try 'Adj Close', fallback to 'Close'
            if 'Adj Close' in data:
                self.adj_close = data['Adj Close']
            elif 'Close' in data:
                logging.warning("Yahoo Finance did not return 'Adj Close'. Falling back to 'Close'.")
                self.adj_close = data['Close']
            else:
                raise KeyError("Neither 'Adj Close' nor 'Close' found in downloaded data.")
                
            # Handle single ticker (yfinance returns a Series instead of a DataFrame)
            if isinstance(self.adj_close, pd.Series):
                self.adj_close = self.adj_close.to_frame(name=self.tickers[0])
                
            # Clean data: Forward fill missing days (halts/holidays), drop completely empty rows
            self.adj_close = self.adj_close.ffill().dropna(how='all')
            logging.info("Data fetching and cleaning complete.")
            
            return self.adj_close
            
        except Exception as e:
            logging.error(f"Failed to fetch market data: {e}")
            raise

    def get_daily_returns(self) -> pd.DataFrame:
        """Calculates simple daily percentage returns (used for portfolio aggregation)."""
        if self.adj_close is None:
            self.fetch_data()
        return self.adj_close.pct_change().dropna()

    def get_log_returns(self) -> pd.DataFrame:
        """Calculates natural logarithmic returns (used for statistical risk modeling)."""
        if self.adj_close is None:
            self.fetch_data()
        return np.log(self.adj_close / self.adj_close.shift(1)).dropna()