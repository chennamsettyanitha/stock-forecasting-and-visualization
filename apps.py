#how to run
# streamlit run apps.py
'''
  Local URL: http://localhost:8501
  Network URL: http://192.168.61.125:8501'''

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import requests
from datetime import timedelta
import ta

st.set_page_config(layout="wide")
st.title("📈 Stock Forecast Dashboard with Technical Indicators")

# Sidebar Controls
with st.sidebar:
    st.header("🔧 Controls")
    ticker = st.text_input("Stock Ticker", "MSFT")
    horizon = st.slider("Forecast Horizon (days)", 1, 5, 1)
    chart_type = st.radio("Chart Type", ["Line", "Candlestick"])
    show_forecast = st.button("Show Forecast")

# Fetch stock data
def fetch_stock_data(ticker, interval="60min"):
    API_KEY = "UMO8TO6PR887ZDQG"
    url = (
        f"https://www.alphavantage.co/query?function=TIME_SERIES_INTRADAY"
        f"&symbol={ticker}&interval={interval}&outputsize=compact&apikey={API_KEY}"
    )
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()

        ts_key = f"Time Series ({interval})"
        if ts_key not in data:
            st.warning("Switching to Daily data due to intraday limit.")
            interval = "Daily"
            url = (
                f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY"
                f"&symbol={ticker}&outputsize=compact&apikey={API_KEY}"
            )
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            ts_key = "Time Series (Daily)"

        ts_data = data[ts_key]
        df = pd.DataFrame.from_dict(ts_data, orient="index").sort_index()
        df.index = pd.to_datetime(df.index)
        df.columns = ['open', 'high', 'low', 'close', 'volume']
        df = df.astype(float)
        return df
    except Exception as e:
        st.error(f"❌ Failed to fetch data: {e}")
        return pd.DataFrame()

def add_technical_indicators(df):
    df['SMA20'] = ta.trend.sma_indicator(df['close'], window=20)
    bb = ta.volatility.BollingerBands(close=df['close'], window=20)
    df['BB_upper'] = bb.bollinger_hband()
    df['BB_lower'] = bb.bollinger_lband()
    df['RSI'] = ta.momentum.rsi(df['close'], window=14)
    return df

# Main logic
if ticker:
    df = fetch_stock_data(ticker)

    if not df.empty and len(df) >= 60:
        df = add_technical_indicators(df)

        st.subheader("📊 Historical Stock Prices with Indicators")
        fig1 = go.Figure()

        if chart_type == "Line":
            fig1.add_trace(go.Scatter(x=df.index, y=df['close'], name='Close Price'))
        else:
            fig1.add_trace(go.Candlestick(
                x=df.index,
                open=df['open'], high=df['high'], low=df['low'], close=df['close'],
                name="Candlestick"
            ))

        fig1.add_trace(go.Scatter(x=df.index, y=df['SMA20'], name='SMA20', line=dict(dash='dot')))
        fig1.add_trace(go.Scatter(x=df.index, y=df['BB_upper'], name='Bollinger Upper', line=dict(color='gray', dash='dot')))
        fig1.add_trace(go.Scatter(x=df.index, y=df['BB_lower'], name='Bollinger Lower', line=dict(color='gray', dash='dot')))
        fig1.update_layout(xaxis_title="Date", yaxis_title="Price")
        st.plotly_chart(fig1, use_container_width=True)

        st.subheader("📈 RSI (Momentum Indicator)")
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='RSI'))
        fig_rsi.update_layout(yaxis_range=[0, 100], shapes=[
            dict(type='line', y0=70, y1=70, x0=df.index.min(), x1=df.index.max(), line=dict(color='red', dash='dash')),
            dict(type='line', y0=30, y1=30, x0=df.index.min(), x1=df.index.max(), line=dict(color='green', dash='dash'))
        ])
        st.plotly_chart(fig_rsi, use_container_width=True)

        st.download_button("Download Historical Data", data=df.to_csv().encode('utf-8'), file_name=f"{ticker}_historical.csv", mime='text/csv')

        if show_forecast:
            last_60_close = df['close'].values[-60:].reshape(-1, 1).tolist()

            try:
                response = requests.post("http://127.0.0.1:5000/predict", json={"input": last_60_close, "horizon": horizon})
                if response.status_code == 200:
                    forecasts = response.json()['forecast']
                    if len(forecasts) != horizon:
                        st.error(f"❌ Mismatch in forecast length: expected {horizon}, got {len(forecasts)}")
                    else:
                        forecast_dates = [df.index[-1] + timedelta(days=i) for i in range(1, horizon + 1)]

                        st.success("🔮 Forecast Completed")

                        fig2 = go.Figure()
                        fig2.add_trace(go.Scatter(x=df.index, y=df['close'], name='Historical'))
                        fig2.add_trace(go.Scatter(x=forecast_dates, y=forecasts, mode='lines+markers', name='Forecast', line=dict(color='red')))
                        fig2.update_layout(title="📈 Forecast Result", xaxis_title="Date", yaxis_title="Price")
                        st.plotly_chart(fig2, use_container_width=True)

                        forecast_df = pd.DataFrame({'Date': forecast_dates, 'Forecast': forecasts})
                        st.download_button("Download Forecast Data", data=forecast_df.to_csv(index=False).encode('utf-8'), file_name="forecast.csv", mime='text/csv')
                else:
                    st.error(f"API Error: {response.text}")
            except Exception as e:
                st.error(f"❌ Forecast failed: {e}")
    else:
        st.warning("Please enter a valid stock ticker and ensure at least 60 data points are available.")
