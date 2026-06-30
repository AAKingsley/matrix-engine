import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import time
from scipy.signal import argrelextrema

# --------------------------------------------------------------------
# COMPONENT CONFIGURATION & INITIALIZATION
# --------------------------------------------------------------------
st.set_page_config(layout="wide", page_title="Atlas Algorithmic Terminal")

st.markdown("""
    <style>
        .reportview-container { background: #0A0E17; color: #E2E8F0; }
        .stAlert { background-color: #111827 !important; border: 1px solid #1F2937 !important; }
    </style>
""", unsafe_allow_html=True)

st.title("🎛️ Atlas Quant: Institutional Structure Matrix")
st.markdown("---")

# --------------------------------------------------------------------
# LIVE MATRIX CONTROL PANEL (SIDEBAR)
# --------------------------------------------------------------------
st.sidebar.header("🕹️ Market Control Matrix")

asset_class = st.sidebar.selectbox(
    "Asset Class Selection",
    ["Indices/Futures", "Crypto", "Forex", "Metals/Commodities", "🔍 Custom Ticker Engine"]
)

ticker_dict = {
    "Indices/Futures": {
        "NQ=F": "NASDAQ 100 E-mini", "ES=F": "S&P 500 E-mini", 
        "YM=F": "Dow Jones E-mini", "RTY=F": "Russell 2000 E-mini"
    },
    "Crypto": {
        "BTC-USD": "Bitcoin / USD", "ETH-USD": "Ethereum / USD", "SOL-USD": "Solana / USD"
    },
    "Forex": {
        "EURUSD=X": "EUR/USD", "GBPUSD=X": "GBP/USD", "JPY=X": "USD/JPY"
    },
    "Metals/Commodities": {
        "GC=F": "Gold Futures", "SI=F": "Silver Futures", "CL=F": "Crude Oil Futures"
    }
}

if asset_class == "🔍 Custom Ticker Engine":
    custom_input = st.sidebar.text_input("Search Ticker Symbol (e.g., AAPL, NVDA, EURCHF=X):", value="AAPL").upper().strip()
    selected_symbol = custom_input
    try:
        ticker_meta = yf.Ticker(selected_symbol)
        info = ticker_meta.info
        long_name = info.get('longName', info.get('shortName', selected_symbol))
        display_name = f"Found: {long_name} ({selected_symbol})"
    except Exception:
        display_name = f"Custom Engine Vector ({selected_symbol})"
else:
    ticker_options = ticker_dict[asset_class]
    selected_symbol = st.sidebar.selectbox("Instrument Grid", list(ticker_options.keys()), format_func=lambda x: ticker_options[x])
    display_name = ticker_options[selected_symbol]

timeframe = st.sidebar.selectbox("Trading Timeframe", ["1m", "5m", "15m", "1h", "4h", "1d"], index=2)

selected_pattern = st.sidebar.selectbox(
    "Select Single Pattern to Monitor",
    [
        "Double Top", "Double Bottom", "Head & Shoulders", "Cup & Handle",
        "Bull Flag", "Bear Flag", "Bull Pennant", "Bear Pennant",
        "Ascending Triangle", "Descending Triangle", "Falling Wedge", "Rising Wedge"
    ]
)

# UPGRADE: Added interactive dashboard filter controls
st.sidebar.markdown("---")
st.sidebar.subheader("🛡️ Algorithmic Risk Management")
strict_mode = st.sidebar.toggle("Enforce Vol / Trend Filters", value=False)

period_map = {"1m": "1d", "5m": "5d", "15m": "5d", "1h": "30d", "4h": "60d", "1d": "1y"}

# --------------------------------------------------------------------
# ADVANCED FEEDS & MULTI-TIMEFRAME TREND SHIELD ENGINE
# --------------------------------------------------------------------
@st.cache_data(ttl=5)
def fetch_terminal_data(ticker, tf):
    try:
        df = yf.download(tickers=ticker, period=period_map[tf], interval=tf, progress=False, multi_level_index=False)
        if df.empty:
            return pd.DataFrame(), None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [str(col).strip() for col in df.columns]
        
        df_4h = yf.download(tickers=ticker, period="60d", interval="4h", progress=False, multi_level_index=False)
        if not df_4h.empty:
            if isinstance(df_4h.columns, pd.MultiIndex):
                df_4h.columns = df_4h.columns.get_level_values(0)
            df_4h.columns = [str(col).strip() for col in df_4h.columns]
            ema_4h = df_4h['Close'].ewm(span=200, adjust=False).mean().iloc[-1]
        else:
            ema_4h = None
            
        return df, ema_4h
    except Exception:
        return pd.DataFrame(), None

df, macro_200_ema = fetch_terminal_data(selected_symbol, timeframe)

# --------------------------------------------------------------------
# CORE ALGORITHMIC SCANNERS
# --------------------------------------------------------------------
if df.empty or len(df) < 40:
    st.error(f"❌ Failed to coordinate streaming array synchronization for '{selected_symbol}'. Check ticker syntax.")
else:
    high_low = df['High'] - df['Low']
    high_cp = np.abs(df['High'] - df['Close'].shift())
    low_cp = np.abs(df['Low'] - df['Close'].shift())
    tr = pd.concat([high_low, high_cp, low_cp], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(window=14).mean().bfill()
    df['Vol_SMA'] = df['Volume'].rolling(window=20).mean().bfill()

    pattern_confirmed = False
    bias = "LONG"
    entry_p, sl_p, tp_p = 0.0, 0.0, 0.0
    
    lookback_window = df.iloc[-30:]
    idx_space = lookback_window.index
    closes = lookback_window['Close'].values
    highs = lookback_window['High'].values
    lows = lookback_window['Low'].values
    x_axis = np.arange(len(closes))
    
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name="Market Feed"
    ))

    current_atr = df['ATR'].iloc[-1]
    last_close = df['Close'].iloc[-1]
    last_volume = df['Volume'].iloc[-1]
    volume_threshold = df['Vol_SMA'].iloc[-1] * 1.5

    local_max_idx = argrelextrema(highs, np.greater, order=2)[0]
    local_min_idx = argrelextrema(lows, np.less, order=2)[0]

    # Pattern Engine Computations
    if selected_pattern == "Cup & Handle":
        poly_coefficients = np.polyfit(x_axis, closes, 2)
        quadratic_fitted = np.polyval(poly_coefficients, x_axis)
        
        residuals = closes - quadratic_fitted
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((closes - np.mean(closes))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        if poly_coefficients[0] > 0 and r_squared > 0.85:
            cup_top = max(quadratic_fitted[0], quadratic_fitted[-1])
            fill_x = list(idx_space) + [idx_space[-1], idx_space[0]]
            fill_y = list(quadratic_fitted) + [cup_top, cup_top]
            
            fig.add_trace(go.Scatter(x=fill_x, y=fill_y, fill='toself', fillcolor='rgba(255, 215, 0, 0.06)', mode='lines', line=dict(color='yellow', width=2.5), name='Cup Accumulation Bowl'))
            pattern_confirmed = True
            bias = "LONG"

    elif selected_pattern == "Head & Shoulders":
        if len(local_max_idx) >= 3 and len(local_min_idx) >= 2:
            p_max = local_max_idx[-3:]
            p_min = local_min_idx[-2:]
            
            if p_max[0] < p_min[0] < p_max[1] < p_min[1] < p_max[2]:
                ls, head, rs = highs[p_max[0]], highs[p_max[1]], highs[p_max[2]]
                v1, v2 = lows[p_min[0]], lows[p_min[1]]
                
                if head > ls and head > rs and abs(ls - rs) / ls < 0.05:
                    struct_x = [idx_space[p_max[0]], idx_space[p_min[0]], idx_space[p_max[1]], idx_space[p_min[1]], idx_space[p_max[2]]]
                    struct_y = [ls, v1, head, v2, rs]
                    fig.add_trace(go.Scatter(x=struct_x, y=struct_y, mode='lines+markers', line=dict(color='teal', width=3), name='H&S Framework'))
                    
                    slope_neck = (v2 - v1) / (p_min[1] - p_min[0])
                    ext_x = np.array([p_min[0], len(closes)-1])
                    ext_y = v1 + slope_neck * (ext_x - p_min[0])
                    fig.add_trace(go.Scatter(x=[idx_space[p_min[0]], idx_space[-1]], y=ext_y, mode='lines', line=dict(color='cyan', width=2, dash='dash'), name='Sloping Neckline'))
                    
                    pattern_confirmed = True
                    bias = "SHORT"

    elif selected_pattern == "Double Top":
        if len(local_max_idx) >= 2 and len(local_min_idx) >= 1:
            m_top = local_max_idx[-2:]
            trough_idx = local_min_idx[-1]
            top1, top2 = highs[m_top[0]], highs[m_top[1]]
            
            if abs(top1 - top2) / top1 <= 0.015:
                struct_x = [idx_space[m_top[0]], idx_space[trough_idx], idx_space[m_top[1]]]
                struct_y = [top1, lows[trough_idx], top2]
                fig.add_trace(go.Scatter(x=struct_x, y=struct_y, mode='lines+markers', line=dict(color='crimson', width=3), name='Double Top Structure'))
                pattern_confirmed = True
                bias = "SHORT"

    elif selected_pattern == "Double Bottom":
        if len(local_min_idx) >= 2 and len(local_max_idx) >= 1:
            m_bot = local_min_idx[-2:]
            peak_idx = local_max_idx[-1]
            bot1, bot2 = lows[m_bot[0]], lows[m_bot[1]]
            
            if abs(bot1 - bot2) / bot1 <= 0.015:
                struct_x = [idx_space[m_bot[0]], idx_space[peak_idx], idx_space[m_bot[1]]]
                struct_y = [bot1, highs[peak_idx], bot2]
                fig.add_trace(go.Scatter(x=struct_x, y=struct_y, mode='lines+markers', line=dict(color='cyan', width=3), name='Double Bottom Structure'))
                pattern_confirmed = True
                bias = "LONG"

    else:
        half_len = len(closes) // 2
        slope_h, inc_h = np.polyfit(x_axis[half_len:], highs[half_len:], 1)
        slope_l, inc_l = np.polyfit(x_axis[half_len:], lows[half_len:], 1)
        
        fit_x = x_axis[half_len:]
        fit_timestamps = idx_space[half_len:]

        if selected_pattern == "Bull Flag" and slope_h < 0 and slope_l < 0:
            pattern_confirmed, bias = True, "LONG"
        elif selected_pattern == "Bear Flag" and slope_h > 0 and slope_l > 0:
            pattern_confirmed, bias = True, "SHORT"
        elif selected_pattern == "Bull Pennant" and slope_h < -0.0005 and slope_l > 0.0005:
            pattern_confirmed, bias = True, "LONG"
        elif selected_pattern == "Bear Pennant" and slope_h < -0.0005 and slope_l > 0.0005:
            pattern_confirmed, bias = True, "SHORT"
        elif selected_pattern == "Ascending Triangle" and abs(slope_h) < 0.001 and slope_l > 0.001:
            pattern_confirmed, bias = True, "LONG"
        elif selected_pattern == "Descending Triangle" and abs(slope_l) < 0.001 and slope_h < -0.001:
            pattern_confirmed, bias = True, "SHORT"
        elif selected_pattern == "Falling Wedge" and slope_h < -0.001 and slope_l < -0.0005 and slope_h < slope_l:
            pattern_confirmed, bias = True, "LONG"
        elif selected_pattern == "Rising Wedge" and slope_l > 0.001 and slope_h > 0.0005 and slope_l > slope_h:
            pattern_confirmed, bias = True, "SHORT"

        if pattern_confirmed:
            fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_h * fit_x + inc_h, mode='lines', line=dict(color='#38BDF8', width=2.5), name='Upper Resistance'))
            fig.add_trace(go.Scatter(x=fit_timestamps, y=slope_l * fit_x + inc_l, mode='lines', line=dict(color='#F43F5E', width=2.5), name='Lower Support'))

    # ----------------------------------------------------------------
    # ADVANCED THREE-LAYER SYSTEM CONFIRMATION GATES (UPDATED)
    # ----------------------------------------------------------------
    signal_blocked = False
    block_reason = ""

    if pattern_confirmed:
        if strict_mode:
            if last_volume < volume_threshold:
                signal_blocked = True
                block_reason = f"Volume validation failed ({last_volume:,.0f} < 1.5x SMA Requirement: {volume_threshold:,.0f})"
                
            if macro_200_ema is not None and not signal_blocked:
                if bias == "LONG" and last_close < macro_200_ema:
                    signal_blocked = True
                    block_reason = f"BUY signal blocked by Trend Shield (Price below 4H 200 EMA)"
                elif bias == "SHORT" and last_close > macro_200_ema:
                    signal_blocked = True
                    block_reason = f"SELL signal blocked by Trend Shield (Price above 4H 200 EMA)"

    # Plot Target Overlays if gate checks clear
    if pattern_confirmed and not signal_blocked:
        entry_p = last_close
        if bias == "LONG":
            sl_p = entry_p - (1.5 * current_atr)
            tp_p = entry_p + (3.0 * current_atr)
            arrow_color = "#00FFE0"
        else:
            sl_p = entry_p + (1.5 * current_atr)
            tp_p = entry_p - (3.0 * current_atr)
            arrow_color = "#FF0055"

        st.info(f"⚡ **ORDER MATRIX CONFIRMED:** {selected_pattern.upper()} | Bias: **{bias}**")
        
        fig.add_annotation(
            x=df.index[-1], y=entry_p, text=f"{bias}",
            showarrow=True, arrowhead=3, arrowsize=1.5, arrowcolor=arrow_color,
            font=dict(color="white", size=14, weight="bold"), bgcolor=arrow_color, bordercolor="white"
        )

        x_span = [df.index[-20], df.index[-1]]
        fig.add_trace(go.Scatter(x=x_span, y=[entry_p, entry_p], mode='lines', line=dict(color='white', width=1.5, dash='dash'), showlegend=False))
        fig.add_annotation(x=df.index[-1], y=entry_p, text=f"ENTRY {entry_p:,.2f}", xanchor="left", bgcolor="#1E293B", font=dict(color="white"))
        
        fig.add_trace(go.Scatter(x=x_span, y=[sl_p, sl_p], mode='lines', line=dict(color='#FF0055', width=2), showlegend=False))
        fig.add_annotation(x=df.index[-1], y=sl_p, text=f"SL {sl_p:,.2f}", xanchor="left", bgcolor="#FF0055", font=dict(color="white"))
        
        fig.add_trace(go.Scatter(x=x_span, y=[tp_p, tp_p], mode='lines', line=dict(color='#00FF66', width=2), showlegend=False))
        fig.add_annotation(x=df.index[-1], y=tp_p, text=f"TP {tp_p:,.2f}", xanchor="left", bgcolor="#00FF66", font=dict(color="white"))
    else:
        if pattern_confirmed and signal_blocked:
            st.warning(f"🛑 **GEOMETRIC SHAPE FILTERED OUT:** {selected_pattern.upper()} detected but blocked. Reason: {block_reason}")
        else:
            st.warning(f"📡 Terminal Loop Scanning... Monitoring Order Flow Matrix for '{selected_pattern}'. No Active Verified Confirmation Found.")

    # Render Display Engine
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=750,
        template="plotly_dark",
        paper_bgcolor="#0A0E17",
        plot_bgcolor="#0A0E17",
        margin=dict(l=10, r=60, t=20, b=10),
        xaxis=dict(type='category', gridcolor='#1E293B'),
        yaxis=dict(gridcolor='#1E293B', side='right')
    )
    
    st.plotly_chart(fig, width='stretch', key=f"terminal_canvas_{time.time_ns()}")

# Live iteration automation loops
time.sleep(10)
st.rerun()
