from data_loader import MarketDataLoader
from portfolio import Portfolio
from analytics.performance import PerformanceAnalytics  # <--- NEW IMPORT
import logging
from analytics.risk import RiskAnalytics
from analytics.optimization import PortfolioOptimization
from analytics.benchmark import BenchmarkAnalytics

logging.getLogger('yfinance').setLevel(logging.CRITICAL)

def run_verification():
    print("--- Starting Platform Verification ---")
    
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
    weights = [0.25, 0.25, 0.25, 0.25] 
    start_date = '2022-01-01'
    end_date = '2024-01-01'
    
    print(f"\n1. Fetching Market Data for: {tickers}")
    loader = MarketDataLoader(tickers, start_date, end_date)
    price_data = loader.fetch_data()
    
    print("\n2. Initializing Portfolio Engine")
    my_portfolio = Portfolio(tickers, weights, initial_investment=100000.0)
    my_portfolio.ingest_data(price_data)
    
    # --- NEW ANALYTICS SECTION ---
    print("\n3. Running Performance Analytics")
    perf_engine = PerformanceAnalytics(my_portfolio)
    
    cagr = perf_engine.get_cagr()
    total_ret = perf_engine.get_total_return()
    
    print(f"Total Return:        {total_ret * 100:.2f}%")
    print(f"Annualized (CAGR):   {cagr * 100:.2f}%")
    
    rolling_1yr = perf_engine.get_rolling_returns(window=252)
    print(f"\nLast 3 days of 1-Year Rolling Returns:")
    print(rolling_1yr.tail(3) * 100) # Displayed as percentages
    # --- NEW RISK SECTION ---
    print("\n4. Running Risk Analytics")
    risk_engine = RiskAnalytics(my_portfolio, risk_free_rate=0.04) # Assuming 4% risk-free rate
    
    ann_vol = risk_engine.get_annualized_volatility()
    sharpe = risk_engine.get_sharpe_ratio(cagr)
    max_dd = risk_engine.get_max_drawdown()
    var_95 = risk_engine.get_historical_var(0.95)
    
    print(f"Annualized Volatility: {ann_vol * 100:.2f}%")
    print(f"Sharpe Ratio:          {sharpe:.2f}")
    print(f"Maximum Drawdown:      {max_dd * 100:.2f}%")
    print(f"Historical VaR (95%):  {var_95 * 100:.2f}% (Worst daily drop expected 1 in 20 days)")

    # --- NEW OPTIMIZATION SECTION ---
    print("\n5. Running Portfolio Optimization Engine (MPT)")
    opt_engine = PortfolioOptimization(my_portfolio, risk_free_rate=0.04)
    
    # Run 10,000 simulations
    opt_engine.simulate_random_portfolios(num_portfolios=10000)
    
    max_sharpe = opt_engine.get_max_sharpe_portfolio()
    min_vol = opt_engine.get_min_variance_portfolio()
    
    print("\n💡 OPTIMAL STRATEGY 1: MAXIMUM SHARPE PORTFOLIO")
    print(f"Expected Return: {max_sharpe['Return'] * 100:.2f}%")
    print(f"Volatility:      {max_sharpe['Volatility'] * 100:.2f}%")
    print(f"Sharpe Ratio:    {max_sharpe['Sharpe_Ratio']:.2f}")
    print("Optimal Allocations:")
    for ticker in tickers:
        print(f"  - {ticker}: {max_sharpe[f'{ticker}_weight'] * 100:.2f}%")
        
    print("\n💡 OPTIMAL STRATEGY 2: MINIMUM VARIANCE PORTFOLIO")
    print(f"Expected Return: {min_vol['Return'] * 100:.2f}%")
    print(f"Volatility:      {min_vol['Volatility'] * 100:.2f}%")
    print(f"Sharpe Ratio:    {min_vol['Sharpe_Ratio']:.2f}")
    print("Optimal Allocations:")
    for ticker in tickers:
        print(f"  - {ticker}: {min_vol[f'{ticker}_weight'] * 100:.2f}%")

    # --- NEW BENCHMARK SECTION ---
    print("\n6. Running Benchmark Analytics (vs SPY)")
    bench_engine = BenchmarkAnalytics(my_portfolio, benchmark_ticker='SPY', risk_free_rate=0.04)
    
    beta = bench_engine.get_beta()
    alpha = bench_engine.get_alpha(cagr)
    te = bench_engine.get_tracking_error()
    
    print(f"Beta vs SPY:          {beta:.2f}")
    print(f"Alpha:                {alpha * 100:.2f}%")
    print(f"Tracking Error:       {te * 100:.2f}%")
    print("\n--- ✅ Verification Complete! ---")

if __name__ == "__main__":
    run_verification()