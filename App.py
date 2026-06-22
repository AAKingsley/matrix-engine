import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import pandas as pd
import numpy as np

st.set_page_config(layout="wide", page_title="Atlas Master Recognition Engine")
st.title("📊 Atlas Engine: Advanced Market Structure Terminal")
st.markdown("---")

# --------------------------------------------------------------------
# LIVE AUTO-REFRESH ENGINE (Runs continually on background loop)
# --------------------------------------------------------------------
st.components.v1.html(
    """
    <script>
        var setIntervalId = window.parent.setInterval(function () {
            var button = window.parent.document.querySelector("button[title='Rerun']");
            if (button) {
                button.click();
            }
        }, 10000); // Silent heartbeat ping every 10 seconds
    </script>
    """,
    height=0,
)

# --------------------------------------------------------------------
# CONTROL PANEL - UPGRADED TO 24/7 LIVE REAL-TIME FUTURES
# --------------------------------------------------------------------
st.sidebar.header("🕹️ Market Control Panel")
asset_class = st.sidebar.selectbox(
    "Select Asset Class", 
    ["Crypto", "Forex", "Stocks", "Metals/Commodities", "Indices/Futures", "🔍 Custom Ticker Search"]
)

ticker_dict = {
    "Crypto": {
        "BTC-USD": "Bitcoin (BTC)", "ETH-USD": "Ethereum (ETH)", "SOL-USD": "Solana (SOL)",
        "BNB-USD": "Binance Coin (BNB)", "XRP-USD": "Ripple (XRP)", "ADA-USD": "Cardano (ADA)",
        "DOGE-USD": "Dogecoin (DOGE)", "AVAX-USD": "Avalanche (AVAX)", "LINK-USD": "Chainlink (LINK)"
    },
    "Forex": {
        "EURUSD=X": "EUR/USD", "GBPUSD=X": "GBP/USD", "USDJPY=X": "USD/JPY",
        "GBPJPY=X": "GBP/JPY", "AUDUSD=X": "AUD/USD", "USDCAD=X": "USD/CAD",
        "USDCHF=X": "USD/CHF", "NZDUSD=X": "NZD/USD"
    },
    "Stocks": {
        "AAPL": "Apple (AAPL)", "TSLA": "Tesla (TSLA)", "NVDA": "NVIDIA (NVDA)",
        "AMZN": "Amazon (AMZN)", "GOOGL": "Google (GOOGL)", "MSFT": "Microsoft (MSFT)",
        "META": "Meta (META)", "AMD": "AMD", "NFLX": "Netflix (NFLX)"
    },
    "Metals/Commodities": {
        "GC=F": "Gold Futures", "SI=F": "Silver Futures", "CL=F": "Crude Oil (WTI)", 
        "BZ=F": "Brent Crude Oil", "NG=F": "Natural Gas"
    },
    "Indices/Futures": {
        "NQ=F": "NASDAQ 100 Real-Time Futures", 
        "ES=F": "S&P 500 Real-Time Futures", 
        "YM=F": "Dow Jones Real-Time Futures",
        "^FTSE": "FTSE 100 Index (UK)",
        "^N225": "Nikkei 225 (Japan)"
    }
}

if asset_class == "🔍 Custom Ticker Search":
    custom_symbol = st.sidebar.text_input("Enter Yahoo Finance Ticker Symbol:", value="NQ=F").upper().strip()
    selected_symbol = custom_symbol
    display_name = f"Custom Asset ({custom_symbol})"
else:
    available_tickers = ticker_dict[asset_class]
    selected_symbol = st.sidebar.selectbox("Select Instrument", list(available_tickers.keys()), format_func=lambda x: available_tickers[x])
    display_name = available_tickers[selected_symbol]

timeframe = st.sidebar.selectbox("Timeframe", ["15m", "1h", "4h", "1d"], index=0) # Default to 15m for lower latency testing

st.subheader("🎯 Active Pattern Analysis Window")
selected_pattern = st.selectbox(
    "Choose Pattern to Overlay:",
    [
        "1. Bullish / Bearish Flag", 
        "2. Bullish / Bearish Pennant", 
        "3. Ascending Triangle", 
        "4. Descending Triangle", 
        "5. Falling Wedge", 
        "6. Rising Wedge",
        "7. Bullish / Bearish Rectangle",
        "8. Ascending / Descending Staircase",
        "9. Cup and Handle"
    ]
)

@st.cache_data(ttl=2) # Drop data cache delay to 2 seconds for fresh streaming
def load_data(ticker, tf_period):
    period_map = {"15m": "5d", "1h": "30d", "4h": "60d", "1d": "1y"}
    try:
        df = yf.download(tickers=ticker, period=period_map[tf_period], interval=tf_period, progress=False, multi_level_index=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [str(col).strip() for col in df.columns]
        return df
    except Exception:
        return pd.DataFrame()

with st.spinner("Streaming high-speed global futures feed..."):
    df = load_data(selected_symbol, timeframe)

required_cols = ['Open', 'High', 'Low', 'Close']
has_required_cols = all(col in df.columns for col in required_cols) if not df.empty else False

if df.empty or len(df) < 60 or not has_required_cols:
    st.error(f"❌ Synchronizing real-time data arrays for '{selected_symbol}'...")
else:
    st.info(f"Connected to Live Feed | Asset: **{display_name}** ({timeframe}) | Active Loop Scanning...")
    
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name="Candlesticks"
    ))

    total_candles = len(df)
    pattern_found = False
    lookback = 30
    
    entry_p = 0
    sl_p = 0
    tp_p = 0
    trade_dir = "" 
    execution_x = None

    for shift in range(0, min(35, total_candles - lookback)):
        start_idx = total_candles - lookback - shift
        end_idx = total_candles - shift
        
        p_df = df.iloc[start_idx:end_idx]
        prices = p_df['Close'].values
        highs = p_df['High'].values
        lows = p_df['Low'].values
        x_axis = p_df.index
        
        pole_start = 0
        pole_end = 14
        pole_move = prices[pole_end] - prices[pole_start]
        pole_pct = (pole_move / prices[pole_start]) * 100
        
        channel_highs = highs[pole_end:]
        channel_lows = lows[pole_end:]
        channel_x = np.arange(len(channel_highs))
        
        slope_high, intercept_high = np.polyfit(channel_x, channel_highs, 1)
        slope_low, intercept_low = np.polyfit(channel_x, channel_lows, 1)
        fit_timestamps = x_axis[pole_end:]

        # 1. FLAG
        if "1." in selected_pattern:
            is_bull_flag = (pole_pct > 0.4) and (slope_high < 0) and (slope_low < 0) # Adjusted detection threshold for faster 15m scanning
            is_bear_flag = (pole_pct < -0.4) and (slope_high > 0) and (slope_low > 0)
            if is_bull_flag or is_bear_flag:
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_high * channel_x + intercept_high, mode='lines', line=dict(color='cyan', width=2)))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_low * channel_x + intercept_low, mode='lines', line=dict(color='magenta', width=2)))
                entry_p = prices[-1]
                trade_dir = "BUY" if is_bull_flag else "SELL"
                sl_p = (slope_low * channel_x[-1] + intercept_low) if is_bull_flag else (slope_high * channel_x[-1] + intercept_high)
                risk = abs(entry_p - sl_p)
                tp_p = (entry_p + (risk * 2)) if is_bull_flag else (entry_p - (risk * 2))
                execution_x = fit_timestamps
                pattern_found = True
                break

        # 2. PENNANT
        elif "2." in selected_pattern:
            is_bull_pennant = (pole_pct > 0.4) and (slope_high < -0.001) and (slope_low > 0.001)
            is_bear_pennant = (pole_pct < -0.4) and (slope_high < -0.001) and (slope_low > 0.001)
            if is_bull_pennant or is_bear_pennant:
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_high * channel_x + intercept_high, mode='lines', line=dict(color='orange', width=2)))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_low * channel_x + intercept_low, mode='lines', line=dict(color='yellow', width=2)))
                entry_p = prices[-1]
                trade_dir = "BUY" if is_bull_pennant else "SELL"
                sl_p = (slope_low * channel_x[-1] + intercept_low) if is_bull_pennant else (slope_high * channel_x[-1] + intercept_high)
                risk = abs(entry_p - sl_p)
                tp_p = (entry_p + (risk * 2)) if is_bull_pennant else (entry_p - (risk * 2))
                execution_x = fit_timestamps
                pattern_found = True
                break

        # 3. ASCENDING TRIANGLE
        elif "3." in selected_pattern:
            if (abs(slope_high) < 0.01) and (slope_low > 0.002):
                flat_res = np.full(len(channel_x), np.max(channel_highs))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=flat_res, mode='lines', line=dict(color='red', width=2)))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_low * channel_x + intercept_low, mode='lines', line=dict(color='green', width=2)))
                entry_p = prices[-1]
                trade_dir = "BUY"
                sl_p = (slope_low * channel_x[-1] + intercept_low)
                risk = abs(entry_p - sl_p)
                tp_p = entry_p + (risk * 2)
                execution_x = fit_timestamps
                pattern_found = True
                break

        # 4. DESCENDING TRIANGLE
        elif "4." in selected_pattern:
            if (abs(slope_low) < 0.01) and (slope_high < -0.002):
                flat_sup = np.full(len(channel_x), np.min(channel_lows))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_high * channel_x + intercept_high, mode='lines', line=dict(color='red', width=2)))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=flat_sup, mode='lines', line=dict(color='green', width=2)))
                entry_p = prices[-1]
                trade_dir = "SELL"
                sl_p = (slope_high * channel_x[-1] + intercept_high)
                risk = abs(entry_p - sl_p)
                tp_p = entry_p - (risk * 2)
                execution_x = fit_timestamps
                pattern_found = True
                break

        # 5. FALLING WEDGE
        elif "5." in selected_pattern:
            if (slope_high < -0.002) and (slope_low < -0.001) and (slope_high < slope_low):
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_high * channel_x + intercept_high, mode='lines', line=dict(color='cyan', width=2)))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_low * channel_x + intercept_low, mode='lines', line=dict(color='magenta', width=2)))
                entry_p = prices[-1]
                trade_dir = "BUY"
                sl_p = (slope_low * channel_x[-1] + intercept_low)
                risk = abs(entry_p - sl_p)
                tp_p = entry_p + (risk * 2)
                execution_x = fit_timestamps
                pattern_found = True
                break

        # 6. RISING WEDGE
        elif "6." in selected_pattern:
            if (slope_low > 0.002) and (slope_high > 0.001) and (slope_low > slope_high):
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_high * channel_x + intercept_high, mode='lines', line=dict(color='cyan', width=2)))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_low * channel_x + intercept_low, mode='lines', line=dict(color='magenta', width=2)))
                entry_p = prices[-1]
                trade_dir = "SELL"
                sl_p = (slope_high * channel_x[-1] + intercept_high)
                risk = abs(entry_p - sl_p)
                tp_p = entry_p - (risk * 2)
                execution_x = fit_timestamps
                pattern_found = True
                break

        # 7. RECTANGLE
        elif "7." in selected_pattern:
            if (abs(slope_high) < 0.005) and (abs(slope_low) < 0.005):
                flat_res = np.full(len(channel_x), np.max(channel_highs))
                flat_sup = np.full(len(channel_x), np.min(channel_lows))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=flat_res, mode='lines', line=dict(color='cyan', width=2)))
                fig.add_trace(go.Scatter(x=fit_timestamps, y=flat_sup, mode='lines', line=dict(color='magenta', width=2)))
                entry_p = prices[-1]
                trade_dir = "BUY" if prices[-1] > prices[-2] else "SELL"
                sl_p = flat_sup[-1] if trade_dir == "BUY" else flat_res[-1]
                risk = abs(entry_p - sl_p)
                tp_p = (entry_p + (risk * 2)) if trade_dir == "BUY" else (entry_p - (risk * 2))
                execution_x = fit_timestamps
                pattern_found = True
                break

        # 8. STAIRCASE
        elif "8." in selected_pattern:
            if len(prices) >= 25:
                step1 = np.mean(prices[0:5])
                step2 = np.mean(prices[5:10])
                step3 = np.mean(prices[10:15])
                if (step3 > step2 > step1) or (step3 < step2 < step1):
                    fig.add_trace(go.Scatter(x=fit_timestamps, y=prices[pole_end:], mode='lines', line=dict(color='yellow', width=1.5)))
                    entry_p = prices[-1]
                    trade_dir = "BUY" if step3 > step2 else "SELL"
                    sl_p = np.min(lows) if trade_dir == "BUY" else np.max(highs)
                    risk = abs(entry_p - sl_p)
                    tp_p = (entry_p + (risk * 2)) if trade_dir == "BUY" else (entry_p - (risk * 2))
                    execution_x = fit_timestamps
                    pattern_found = True
                    break

        # 9. CUP AND HANDLE
        elif "9." in selected_pattern:
            mid_idx = len(prices) // 2
            if (prices[0] > prices[mid_idx]) and (prices[-1] > prices[mid_idx]) and (slope_high < 0):
                entry_p = prices[-1]
                trade_dir = "BUY"
                sl_p = prices[mid_idx]
                risk = abs(entry_p - sl_p)
                tp_p = entry_p + (risk * 2)
                execution_x = fit_timestamps
                pattern_found = True
                break

    # --------------------------------------------------------------------
    # PLOTTING RISK LEVEL OVERLAYS
    # --------------------------------------------------------------------
    if pattern_found:
        st.success(f"🔥 **Dynamic Setup Found!** Plotted target levels to active dashboard metrics cards.")
        fig.add_trace(go.Scatter(x=[execution_x[0], execution_x[-1]], y=[entry_p, entry_p], mode='lines', line=dict(color='white', width=2, dash='dot'), name="Entry Line"))
        fig.add_trace(go.Scatter(x=[execution_x[0], execution_x[-1]], y=[sl_p, sl_p], mode='lines', line=dict(color='red', width=2.5), name="STOP LOSS (SL)"))
        fig.add_trace(go.Scatter(x=[execution_x[0], execution_x[-1]], y=[tp_p, tp_p], mode='lines', line=dict(color='green', width=2.5), name="TAKE PROFIT (TP)"))
        
        arrow_color = "Green" if trade_dir == "BUY" else "Red"
        fig.add_annotation(
            x=execution_x[-1], y=entry_p, text=f"➡️ ORDER: {trade_dir}", 
            showarrow=True, arrowhead=3, arrowcolor=arrow_color, font=dict(color=arrow_color, size=14, weight='bold')
        )
        
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**🟢 ENTRY ORDER POINT:** `{entry_p:,.2f}`")
        c2.markdown(f"**🔴 RISK LIMIT (SL):** `{sl_p:,.2f}`")
        c3.markdown(f"**🎯 REWARD TARGET (TP):** `{tp_p:,.2f}`")
    else:
        st.warning("Monitoring order book trends... No textbook matches found in active candle strings.")

    # Render Display
    fig.update_layout(xaxis_rangeslider_visible=False, height=650, template="plotly_dark", margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(type='category'))
    st.plotly_chart(fig, width='stretch')