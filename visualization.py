import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

class PortfolioVisualizer:
    """
    Generates professional-grade financial charts using Plotly.
    """
    
    @staticmethod
    def plot_portfolio_growth(growth_series: pd.Series):
        fig = px.line(growth_series, title="Portfolio Growth (Initial Investment ₹100k)", 
                      labels={'value': 'Value (₹)', 'Date': 'Date'},
                      template="plotly_white")
        fig.update_traces(line_color='#00CC96', line_width=3)
        return fig

    @staticmethod
    def plot_efficient_frontier(sim_results: pd.DataFrame):
        fig = px.scatter(sim_results, x='Volatility', y='Return', color='Sharpe_Ratio',
                         title="Efficient Frontier (Monte Carlo Simulation)",
                         labels={'Volatility': 'Annualized Volatility', 'Return': 'Annualized Return'},
                         color_continuous_scale='Viridis',
                         template="plotly_white")
        fig.update_layout(coloraxis_colorbar=dict(title="Sharpe Ratio"))
        return fig

    @staticmethod
    def plot_correlation_heatmap(returns_df: pd.DataFrame):
        corr = returns_df.corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto",
                        title="Asset Correlation Heatmap",
                        color_continuous_scale='RdBu_r')
        return fig

    @staticmethod
    def plot_drawdown(returns_series: pd.Series):
        cumulative = (1 + returns_series).cumprod()
        drawdown = (cumulative / cumulative.cummax()) - 1
        fig = px.area(drawdown, title="Portfolio Drawdown Curve",
                      labels={'value': 'Drawdown %', 'Date': 'Date'},
                      template="plotly_white")
        fig.update_traces(line_color='#EF553B')
        return fig