import streamlit as st
import pandas as pd
from data_loader import MarketDataLoader
from portfolio import Portfolio
from analytics.performance import PerformanceAnalytics
from analytics.risk import RiskAnalytics
from analytics.optimization import PortfolioOptimization
from visualization import PortfolioVisualizer

# Page Setup
st.set_page_config(page_title="Institutional Analytics", layout="wide")

st.title("📈 Portfolio Risk & Performance Platform")
st.markdown("---")

# Sidebar - Configuration
st.sidebar.header("Configuration")
tickers_input = st.sidebar.text_input("Tickers (Comma-separated)", "AAPL,MSFT,NVDA,TSLA")
investment = st.sidebar.number_input("Initial Investment (₹)", value=100000)
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2023-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2026-01-01"))

if st.sidebar.button("Execute Analysis"):
    tickers = [t.strip().upper() for t in tickers_input.split(",")]
    
    # Data Pipeline
    loader = MarketDataLoader(tickers, str(start_date), str(end_date))
    price_data = loader.fetch_data()
    
    # Portfolio Engine (Equal Weighted for Demo)
    weights = [1/len(tickers)] * len(tickers)
    my_port = Portfolio(tickers, weights, initial_investment=investment)
    my_port.ingest_data(price_data)
    
    # Analytics Engines
    perf = PerformanceAnalytics(my_port)
    risk = RiskAnalytics(my_port)
    opt = PortfolioOptimization(my_port)
    
    # Metric Cards (Top Row)
    cagr = perf.get_cagr()
    sharpe = risk.get_sharpe_ratio(cagr)
    mdd = risk.get_max_drawdown()
    
    m1, m2, m3 = st.columns(3)
    m1.metric("CAGR", f"{cagr*100:.2f}%")
    m2.metric("Sharpe Ratio", f"{sharpe:.2f}")
    m3.metric("Max Drawdown", f"{mdd*100:.2f}%")
    
    st.markdown("---")
    
    # Dashboard Tabs
    tab1, tab2, tab3 = st.tabs(["Performance", "Risk & Diversification", "Optimization"])
    
    with tab1:
        st.subheader("Growth Analysis")
        st.plotly_chart(PortfolioVisualizer.plot_portfolio_growth(my_port.get_cumulative_growth()), use_container_width=True)
        
    with tab2:
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.subheader("Correlation Matrix")
            st.plotly_chart(PortfolioVisualizer.plot_correlation_heatmap(my_port.returns_data), use_container_width=True)
        with col_r2:
            st.subheader("Drawdown Curve")
            st.plotly_chart(PortfolioVisualizer.plot_drawdown(my_port.portfolio_returns), use_container_width=True)
            
    with tab3:
        st.subheader("Efficient Frontier (Monte Carlo)")
        opt.simulate_random_portfolios(num_portfolios=5000)
        st.plotly_chart(PortfolioVisualizer.plot_efficient_frontier(opt.sim_results_df), use_container_width=True)
        st.caption("Each point represents a unique portfolio weight combination.")

else:
    st.info("👈 Enter tickers in the sidebar and click 'Execute Analysis' to begin.")