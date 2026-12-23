import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.market_data import load_market_data
from src.features import make_features
from src.modeling import train_and_evaluate, predict_next_day

st.set_page_config(page_title="StockSense | AI Stock Analytics", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
[data-testid="stMetric"] {
    background:#111c2e;
    border:1px solid #26364d;
    padding:16px;
    border-radius:12px;
}

[data-testid="stMetricLabel"] {
    color:#c5d5e8 !important;
}

[data-testid="stMetricValue"] {
    color:#ffffff !important;
}

[data-testid="stMetricDelta"] {
    color:#8ee6b2 !important;
}.hero {padding:22px 24px; border-radius:16px; background:linear-gradient(120deg,#101d33,#19385a); margin-bottom:18px;}
.hero h1 {margin:0; color:#f4f8ff;} .hero p {color:#c5d5e8; margin:6px 0 0;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>📈 StockSense</h1><p>Interactive stock analytics and next-trading-day price estimation</p></div>', unsafe_allow_html=True)
with st.sidebar:
    st.header("⚙️ Analysis settings")
    ticker = st.text_input("Stock ticker", "AAPL").strip().upper()
    period = st.selectbox("Historical period", ["2y", "5y", "10y", "max"], index=1)
    model_choice = st.selectbox("Prediction model", ["Random Forest", "Linear Regression"], index=0)
    run = st.button("Run analysis", type="primary", use_container_width=True)
    st.caption("Market data is retrieved from Yahoo Finance through yfinance. Availability and accuracy depend on the data provider.")

if "result" not in st.session_state: st.session_state.result = None
if run or st.session_state.result is None:
    if not ticker:
        st.error("Enter a valid ticker symbol.")
        st.stop()
    with st.spinner(f"Loading {ticker} data and training models..."):
        try:
            raw = load_market_data(ticker, period)
            featured = make_features(raw)
            if len(featured) < 150:
                st.error("Not enough historical observations to train reliably. Choose a longer period or another ticker.")
                st.stop()
            result = train_and_evaluate(featured)
            st.session_state.result = (ticker, raw, featured, result)
        except Exception as e:
            st.error(f"Could not complete analysis: {e}")
            st.info("Check the ticker symbol and internet connection, then try again.")
            st.stop()

ticker, raw, featured, result = st.session_state.result
if ticker != st.session_state.get("active_ticker"):
    st.session_state.active_ticker = ticker
result = st.session_state.result[3]
chosen = result["models"][model_choice]
prediction = predict_next_day(chosen["model"], featured)
last_close = float(featured["Price_Today"].iloc[-1])
change = prediction-last_close
pct = change/last_close*100 if last_close else 0

c1,c2,c3,c4 = st.columns(4)
c1.metric("Latest adjusted close", f"${last_close:,.2f}")
c2.metric("Estimated next close", f"${prediction:,.2f}", f"{change:+.2f} ({pct:+.2f}%)")
c3.metric("Test MAE", f"${chosen['metrics']['MAE']:.3f}")
c4.metric("Test RMSE", f"${chosen['metrics']['RMSE']:.3f}")
st.caption(f"Ticker: {ticker} · Latest available market date: {raw.index[-1].date()} · Model: {model_choice}")

left,right=st.columns([1.65,1])
with left:
    st.subheader("Historical price")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=raw.index,y=raw["Close"],name="Close",line=dict(color="#4da3ff",width=2)))
    fig.add_trace(go.Scatter(x=raw.index,y=raw["Close"].rolling(20).mean(),name="20-day average",line=dict(color="#ffb84d",width=1.5)))
    fig.update_layout(template="plotly_dark",height=430,hovermode="x unified",margin=dict(l=10,r=10,t=30,b=10),yaxis_title="Price (currency per share)")
    st.plotly_chart(fig,use_container_width=True)
with right:
    st.subheader("Trading volume")
    vf=go.Figure(go.Bar(x=raw.index,y=raw["Volume"],marker_color="#39b7a5"))
    vf.update_layout(template="plotly_dark",height=430,margin=dict(l=10,r=10,t=30,b=10),yaxis_title="Shares")
    st.plotly_chart(vf,use_container_width=True)

st.subheader("Model evaluation")
metrics=pd.DataFrame([{"Model":n,**v["metrics"]} for n,v in result["models"].items()])
st.dataframe(metrics.style.format({"MAE":"${:.3f}","RMSE":"${:.3f}","MAPE":"{:.2f}%","R2":"{:.3f}"}),use_container_width=True,hide_index=True)
st.caption("Metrics are calculated on a chronological holdout set. Lower MAE/RMSE/MAPE and higher R² are generally preferable. Historical test performance does not guarantee future accuracy.")

st.subheader("Recent actual vs predicted (test period)")
test=result["test_predictions"]
pf=go.Figure()
pf.add_trace(go.Scatter(x=test["Date"],y=test["Actual"],name="Actual",line=dict(color="#4da3ff")))
pf.add_trace(go.Scatter(x=test["Date"],y=test[model_choice],name=model_choice,line=dict(color="#ffb84d")))
pf.update_layout(template="plotly_dark",height=380,hovermode="x unified",margin=dict(l=10,r=10,t=25,b=10),yaxis_title="Adjusted close")
st.plotly_chart(pf,use_container_width=True)

with st.expander("View latest feature data"):
    st.dataframe(featured.tail(20),use_container_width=True)
st.download_button("Download historical data CSV",raw.reset_index().to_csv(index=False).encode(),file_name=f"{ticker}_historical.csv",mime="text/csv")
st.warning("Educational demonstration only. This is a statistical estimate, not financial advice or a guaranteed forecast. The app does not provide investment recommendations.")
