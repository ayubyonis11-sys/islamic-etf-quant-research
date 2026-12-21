# HalalQuant: Islamic ETF Research Platform

Can price, volume and macro signals predict 5-day returns of Shariah-compliant ETFs well enough to beat buy-and-hold after costs?

This project is a research pipeline built to test that question: data ingestion, feature engineering, walk-forward model evaluation, backtesting and a Streamlit dashboard.

> **Status: in progress.** Out-of-sample forecasting results are preliminary. Backtest performance is not yet reliable (see [Known issues](#known-issues)) and is not reported here.

## Universe

| Role | Tickers |
|---|---|
| Islamic ETFs | HLAL, SPUS, SPRE, UMMA |
| Benchmark data | SPY, QQQ, GLD, TLT |
| Macro data | ^VIX, ^TNX, ^TYX |

Data: daily bars from Yahoo Finance, 2019-01-01 to 2024-12-31 (history is shorter for newer funds). Shariah compliance relies on each fund provider's screening; this project does not screen holdings itself.

## Pipeline

1. **Data:** download with retries and store in SQLite through SQLAlchemy.
2. **Features:** 100+ momentum, trend, volatility, volume, return, calendar, macro and benchmark-relative features.
3. **Target:** forward 5-trading-day return.
4. **Models:** XGBoost, LightGBM and CatBoost, with Ridge and Random Forest available. An experimental LSTM is included.
5. **Validation:** 5-fold expanding-window walk-forward splits with a 5-day gap, so overlapping targets do not leak across the split.
6. **Backtest:** long/cash strategies (buy-and-hold, momentum, moving-average crossover, RSI, ML signal) with transaction cost and slippage.
7. **Dashboard:** price and risk views, feature explorer, model leaderboard, backtests and database browser.

## Preliminary results (HLAL, walk-forward, out-of-sample)

| Model | RMSE | MAE | R² | Mean IC |
|---|---|---|---|---|
| CatBoost | 0.0316 | 0.0263 | -1.18 | 0.099 |
| XGBoost | 0.0391 | 0.0329 | -2.53 | 0.092 |
| LightGBM | 0.0406 | 0.0350 | -3.00 | 0.128 |

IC is the Spearman rank correlation between predicted and realized returns.

**Reading these:** negative R² means the return forecasts have larger squared error than a constant mean forecast. The positive IC hints at some ranking ability, but it comes from one ETF with overlapping 5-day targets and has not been tested for significance.

## Known issues

- **ML backtest is in-sample.** Each model is refit on the full history and then trades on predictions for that same history. It needs to trade on walk-forward predictions only.
- **Backtest cash accounting is wrong.** Buying does not deduct the purchase amount from cash, which distorts returns, drawdowns and risk ratios for every strategy.
- **Execution timing is optimistic.** Some signals trade at the same close used to compute them.
- **LSTM is not evaluated.** Its first 19 predictions in each test fold are missing, which breaks metric calculation.

## Running it

Open `Quant_Research_Platform.ipynb` in Google Colab and run the cells from top to bottom. The notebook installs dependencies, writes the source modules to `halalquant/`, downloads data, trains models and runs backtests.

The last cell serves the dashboard through ngrok. Load your own ngrok token from Colab Secrets and never commit it. The public URL has no login, so stop the cell when you are done.

## Stack

Python, pandas, SQLAlchemy/SQLite, scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch, SHAP, Plotly, Streamlit.

## Disclaimer

For research and education only. Not investment advice or a religious ruling.
