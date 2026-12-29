import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="Zeid AI Scanner V1.1", layout="wide")
st.title("ZEID AI — US Stock Scanner")
st.caption("V1.1 prototype • Manual watchlist • Research only • No order execution")

with st.sidebar:
    st.header("Scanner settings")
    tickers_text = st.text_area("Tickers (comma-separated)", "ELPW, HXHX, TRBG, AKAN, DKI")
    min_price = st.number_input("Minimum price ($)", min_value=0.01, value=0.01, step=0.01)
    max_price = st.number_input("Maximum price ($)", min_value=0.01, value=20.00, step=1.0)
    period = st.selectbox("History", ["5d", "1mo", "3mo"], index=1)
    interval = st.selectbox("Interval", ["5m", "15m", "30m", "60m"], index=0)
    run = st.button("Scan watchlist", type="primary")

st.info("Free-data limitation: this checks only entered symbols. Yahoo Finance intraday and extended-hours availability can vary; this is not a full-market real-time scanner.")

def calc_indicators(df):
    df = df.copy()
    for c in ["High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["High", "Low", "Close"])
    if df.empty:
        return df
    high, low, close = df["High"], df["Low"], df["Close"]
    vol = df["Volume"].fillna(0).clip(lower=0)
    typical = (high + low + close) / 3
    raw_money = typical * vol

    direction = typical.diff()
    pos = raw_money.where(direction > 0, 0).rolling(14, min_periods=10).sum()
    neg = raw_money.where(direction < 0, 0).rolling(14, min_periods=10).sum()
    ratio = pos / neg.replace(0, np.nan)
    df["MFI"] = 100 - (100 / (1 + ratio))
    df.loc[(neg == 0) & (pos > 0), "MFI"] = 100
    df.loc[(pos == 0) & (neg > 0), "MFI"] = 0

    # Fix: zero-range candles are neutral, not NaN values that poison CMF's rolling window.
    price_range = high - low
    mfm = ((close - low) - (high - close)) / price_range.replace(0, np.nan)
    mfm = mfm.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    mfv = mfm * vol
    vol_sum = vol.rolling(20, min_periods=10).sum()
    mfv_sum = mfv.rolling(20, min_periods=10).sum()
    df["CMF"] = (mfv_sum / vol_sum.replace(0, np.nan)).where(vol_sum > 0)

    adl = mfv.cumsum()
    df["CHO"] = adl.ewm(span=3, adjust=False, min_periods=3).mean() - adl.ewm(span=10, adjust=False, min_periods=10).mean()

    # Compare this bar's volume with the average of the preceding 20 bars.
    prior_avg = vol.shift(1).rolling(20, min_periods=10).mean()
    df["VolRatio"] = vol / prior_avg.replace(0, np.nan)
    df["ChangePct"] = close.pct_change() * 100
    return df

def scan_one(ticker):
    data = yf.download(ticker, period=period, interval=interval, prepost=True,
                       progress=False, auto_adjust=False, threads=False)
    if data is None or data.empty:
        return None, "No data returned"
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    cols = ["High", "Low", "Close", "Volume"]
    if not all(c in data.columns for c in cols):
        return None, "Missing OHLCV fields"
    x = calc_indicators(data[cols])
    if len(x) < 10:
        return None, "Not enough usable bars"
    last = x.iloc[-1]
    price = float(last["Close"])
    if not min_price <= price <= max_price:
        return None, f"Outside price range (${price:.2f})"
    mfi, cmf, vr = last["MFI"], last["CMF"], last["VolRatio"]
    cho_up = len(x) > 1 and pd.notna(x["CHO"].iloc[-1]) and pd.notna(x["CHO"].iloc[-2]) and x["CHO"].iloc[-1] > x["CHO"].iloc[-2]
    change = float(last["ChangePct"]) if pd.notna(last["ChangePct"]) else 0.0
    score = int(pd.notna(mfi) and mfi > 50) + int(pd.notna(cmf) and cmf > 0) + int(cho_up) + int(pd.notna(vr) and vr > 1.5) + int(change > 0)
    label = "Momentum watch" if score >= 4 else ("Monitor" if score >= 2 else "Weak / wait")
    return {
        "Ticker": ticker, "Price": round(price, 4), "Change %": round(change, 2),
        "MFI": round(float(mfi), 1) if pd.notna(mfi) else "Insufficient data",
        "CMF": round(float(cmf), 3) if pd.notna(cmf) else "Insufficient volume/data",
        "CHO rising": bool(cho_up),
        "Volume ratio": round(float(vr), 2) if pd.notna(vr) else "Insufficient volume",
        "Score / 5": score, "Scanner label": label, "Last bar": str(x.index[-1])
    }, None

if run:
    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_text.split(",") if t.strip()))
    rows, errors = [], []
    if not tickers:
        st.warning("Enter at least one ticker.")
    else:
        progress = st.progress(0)
        for i, ticker in enumerate(tickers):
            result, err = scan_one(ticker)
            if result: rows.append(result)
            else: errors.append(f"{ticker}: {err}")
            progress.progress((i + 1) / len(tickers))
        if rows:
            frame = pd.DataFrame(rows)
            frame["_score"] = pd.to_numeric(frame["Score / 5"], errors="coerce").fillna(-1)
            frame = frame.sort_values("_score", ascending=False).drop(columns="_score")
            st.subheader("Scanner results")
            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button("Download CSV", frame.to_csv(index=False), "zeid_scan.csv", "text/csv")
        if errors:
            st.warning("Some symbols could not be scanned: " + " | ".join(errors))

st.divider()
st.subheader("Indicator notes")
st.markdown("""
- **MFI** measures volume-weighted momentum; it does not prove institutional buying.
- **CMF** estimates buying/selling pressure. Zero-range candles are treated as neutral.
- **CHO rising** means the Chaikin Oscillator is higher than on the prior bar.
- **Volume ratio** compares the current bar with the average of the prior 20 bars.
- Missing volume/data is not treated as a bullish signal. The score is experimental, not a buy/sell instruction.
""")
st.caption("Generated at " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
