import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="Zeid AI Scanner V1", layout="wide")
st.title("ZEID AI — US Stock Scanner")
st.caption("V1 prototype • Watchlist scanner • Paper/research only • No order execution")

with st.sidebar:
    st.header("Scanner settings")
    tickers_text = st.text_area("Tickers (comma-separated)", "AAPL, SOFI, PLTR, HIMS, RKLB")
    min_price = st.number_input("Minimum price ($)", min_value=0.01, value=0.01, step=0.01)
    max_price = st.number_input("Maximum price ($)", min_value=0.01, value=20.00, step=1.0)
    period = st.selectbox("History", ["5d", "1mo", "3mo"], index=0)
    interval = st.selectbox("Interval", ["5m", "15m", "30m", "60m"], index=0)
    run = st.button("Scan watchlist", type="primary")

st.info("Free-data limitation: this prototype checks only the symbols you enter. Yahoo Finance data availability, pre/post-market coverage, and update timing vary; it is not an exchange-wide real-time scanner.")

def calc_indicators(df):
    df = df.dropna().copy()
    high, low, close, vol = df["High"], df["Low"], df["Close"], df["Volume"]
    typical = (high + low + close) / 3
    raw_money = typical * vol
    pos = raw_money.where(typical.diff() > 0, 0).rolling(14).sum()
    neg = raw_money.where(typical.diff() < 0, 0).rolling(14).sum()
    mfr = pos / neg.replace(0, np.nan)
    df["MFI"] = 100 - (100 / (1 + mfr))

    denom = (high - low).replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / denom
    mfv = mfm * vol
    df["CMF"] = mfv.rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)

    adl = (mfm.fillna(0) * vol).cumsum()
    df["CHO"] = adl.ewm(span=3, adjust=False).mean() - adl.ewm(span=10, adjust=False).mean()
    df["VolRatio"] = vol / vol.rolling(20).mean().replace(0, np.nan)
    df["ChangePct"] = close.pct_change() * 100
    return df

def scan_one(ticker):
    data = yf.download(ticker, period=period, interval=interval, prepost=True,
                       progress=False, auto_adjust=False, threads=False)
    if data is None or data.empty:
        return None, "No data returned"
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    needed = ["High", "Low", "Close", "Volume"]
    if not all(c in data.columns for c in needed):
        return None, "Missing OHLCV fields"
    x = calc_indicators(data)
    if x.empty:
        return None, "Not enough data"
    last = x.iloc[-1]
    price = float(last["Close"])
    if not (min_price <= price <= max_price):
        return None, f"Outside price range (${price:.2f})"
    mfi = float(last["MFI"]) if pd.notna(last["MFI"]) else np.nan
    cmf = float(last["CMF"]) if pd.notna(last["CMF"]) else np.nan
    cho_up = len(x) > 1 and x["CHO"].iloc[-1] > x["CHO"].iloc[-2]
    vol_ratio = float(last["VolRatio"]) if pd.notna(last["VolRatio"]) else np.nan
    change = float(last["ChangePct"]) if pd.notna(last["ChangePct"]) else 0.0

    score = 0
    score += int(pd.notna(mfi) and mfi > 50)
    score += int(pd.notna(cmf) and cmf > 0)
    score += int(cho_up)
    score += int(pd.notna(vol_ratio) and vol_ratio > 1.5)
    score += int(change > 0)
    signal = "Momentum watch" if score >= 4 else ("Monitor" if score >= 2 else "Weak / wait")
    return {
        "Ticker": ticker.upper(), "Price": round(price, 4),
        "Change %": round(change, 2),
        "MFI": round(mfi, 1) if pd.notna(mfi) else None,
        "CMF": round(cmf, 3) if pd.notna(cmf) else None,
        "CHO rising": bool(cho_up),
        "Volume ratio": round(vol_ratio, 2) if pd.notna(vol_ratio) else None,
        "Score / 5": score, "Scanner label": signal,
        "Last bar": str(x.index[-1])
    }, None

if run:
    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_text.split(",") if t.strip()))
    if not tickers:
        st.warning("Enter at least one ticker.")
    else:
        rows, errors = [], []
        progress = st.progress(0)
        for i, ticker in enumerate(tickers):
            result, err = scan_one(ticker)
            if result:
                rows.append(result)
            else:
                errors.append(f"{ticker}: {err}")
            progress.progress((i + 1) / len(tickers))
        if rows:
            frame = pd.DataFrame(rows).sort_values(["Score / 5", "Volume ratio"], ascending=False)
            st.subheader("Scanner results")
            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button("Download CSV", frame.to_csv(index=False), "zeid_scan.csv", "text/csv")
        if errors:
            st.warning("Some symbols could not be scanned: " + " | ".join(errors))
        if not rows and not errors:
            st.warning("No results in the selected price range.")

st.divider()
st.subheader("How to interpret the prototype")
st.markdown("""
- **MFI > 50**: positive money-flow reading, not proof of institutional buying.
- **CMF > 0**: buying pressure over the selected lookback, not a guaranteed inflow.
- **CHO rising**: Chaikin oscillator is rising versus the prior bar.
- **Volume ratio > 1.5**: current bar volume exceeds 1.5× its 20-bar average.
- Score is a research filter, not a buy/sell instruction. Validate liquidity, spread, news, and risk independently.
""")
st.caption("Generated at " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
