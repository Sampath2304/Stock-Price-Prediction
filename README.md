# StockSense — Interactive Stock Price Analytics

A Streamlit application for interactive historical stock analysis and next-trading-session price estimation.

## Features
- Search any supported Yahoo Finance ticker (for example AAPL, MSFT, GOOGL, RELIANCE.NS, TCS.NS).
- Select a historical data period.
- Interactive price and volume charts.
- Feature engineering: daily returns, moving averages and rolling volatility.
- Linear Regression and Random Forest comparison.
- Chronological 80/20 holdout evaluation.
- Next-session estimate and downloadable historical data.

## Run locally
Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload this project.
2. Go to https://share.streamlit.io/ and connect GitHub.
3. Choose the repository, branch, and `app.py` as the main file.
4. Deploy. Streamlit Cloud installs dependencies from `requirements.txt`.

## Project structure
```
app.py
requirements.txt
README.md
src/
  __init__.py
  market_data.py
  features.py
  modeling.py
```

## Data and limitations
The app requests market history at runtime using `yfinance` (Yahoo Finance). Data availability, ticker coverage, delays, and provider terms may change. It requires internet access. The default period is five years. Yahoo Finance is an unofficial data source; this is a learning/portfolio project, not a trading system.

The target is the next available trading session's adjusted close. Since the app uses `auto_adjust=True`, Yahoo's adjusted OHLC history is represented in the `Close` field. Features are constructed from data available at the end of each input session, and the target is shifted from the next session. The chronological holdout is for demonstration; repeated model selection on the same holdout can bias reported performance. For rigorous research, add a validation period and final untouched test period.

Predictions are estimates, not guarantees. This application is for educational purposes and is not investment advice.
