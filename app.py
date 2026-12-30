import io
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Zeid AI Scanner V2 Auto", layout="wide")
st.title("ZEID AI — Automatic US Stock Scanner")
st.caption(
    "Automatic NASDAQ + NYSE symbol discovery • Technical research only • "
    "No order execution or buy/sell recommendations"
)

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_us_universe():
    """Load current listed-symbol directories published by Nasdaq Trader."""
    headers = {"User-Agent": "Mozilla/5.0 ZeidAIScanner/2.0"}
    frames = []

    r1 = requests.get(NASDAQ_LISTED_URL, headers=headers, timeout=30)
    r1.raise_for_status()
    nasdaq = pd.read_csv(io.StringIO(r1.text), sep="|", dtype=str)
    nasdaq = nasdaq[nasdaq["Symbol"].notna()]
    nasdaq = nasdaq[~nasdaq["Symbol"].str.contains("File Creation Time", na=False)]
    nasdaq = nasdaq[
        (nasdaq["Test Issue"].fillna("N") == "N")
        & (nasdaq["ETF"].fillna("N") == "N")
    ]
    nasdaq = nasdaq[["Symbol", "Security Name"]].copy()
    nasdaq["Exchange"] = "NASDAQ"
    frames.append(nasdaq)

    r2 = requests.get(OTHER_LISTED_URL, headers=headers, timeout=30)
    r2.raise_for_status()
    other = pd.read_csv(io.StringIO(r2.text), sep="|", dtype=str)
    other = other[other["ACT Symbol"].notna()]
    other = other[~other["ACT Symbol"].str.contains("File Creation Time", na=False)]
    other = other[
        (other["Test Issue"].fillna("N") == "N")
        & (other["ETF"].fillna("N") == "N")
    ]
    other = other[["ACT Symbol", "Security Name", "Exchange"]].copy()
    other = other.rename(columns={"ACT Symbol": "Symbol"})
    # Nasdaq Trader's other-listed directory uses A/B/C/P for NYSE family venues.
    other = other[other["Exchange"].isin(["N", "A", "P"])]
    other["Exchange"] = other["Exchange"].map(
        {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca"}
    ).fillna("Other")
    frames.append(other)

    universe = pd.concat(frames, ignore_index=True)
    universe["Symbol"] = universe["Symbol"].astype(str).str.strip()
    universe = universe[
        universe["Symbol"].str.match(r"^[A-Za-z0-9.\-]+$", na=False)
    ]
    universe["Yahoo Symbol"] = universe["Symbol"].str.replace(".", "-", regex=False)
    universe = universe.drop_duplicates(subset=["Yahoo Symbol"]).reset_index(drop=True)
    return universe


def safe_ratio(num, den):
    return num / den.replace(0, np.nan)


def indicators(data):
    df = data.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = ["High", "Low", "Close", "Volume"]
    if any(c not in df.columns for c in needed):
        return None
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=needed)
    if len(df) < 25:
        return None

    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    flow = typical * df["Volume"]
    change = typical.diff()
    pos = flow.where(change > 0, 0.0).rolling(14, min_periods=14).sum()
    neg = flow.where(change < 0, 0.0).abs().rolling(14, min_periods=14).sum()
    ratio = safe_ratio(pos, neg)
    df["MFI"] = 100 - 100 / (1 + ratio)
    df.loc[(neg == 0) & (pos > 0), "MFI"] = 100
    df.loc[(pos == 0) & (neg > 0), "MFI"] = 0

    spread = (df["High"] - df["Low"]).replace(0, np.nan)
    multiplier = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / spread
    mfv = multiplier.fillna(0) * df["Volume"]
    df["CMF"] = safe_ratio(
        mfv.rolling(20, min_periods=20).sum(),
        df["Volume"].rolling(20, min_periods=20).sum(),
    )
    adl = mfv.cumsum()
    df["CHO"] = adl.ewm(span=3, adjust=False).mean() - adl.ewm(
        span=10, adjust=False
    ).mean()
    prior_volume = df["Volume"].shift(1).rolling(20, min_periods=10).mean()
    df["Volume Ratio"] = safe_ratio(df["Volume"], prior_volume)
    return df


def score(latest):
    points = 0
    if pd.notna(latest["MFI"]) and latest["MFI"] >= 50:
        points += 1
    if pd.notna(latest["CMF"]) and latest["CMF"] > 0:
        points += 1
    if pd.notna(latest["CHO"]) and latest["CHO"] > 0:
        points += 1
    if pd.notna(latest["Volume Ratio"]) and latest["Volume Ratio"] >= 1.5:
        points += 1
    return points


def unpack_download(downloaded, symbol):
    if downloaded is None or downloaded.empty:
        return None
    if isinstance(downloaded.columns, pd.MultiIndex):
        # yfinance commonly returns (Price field, Ticker) for group_by='column'.
        if symbol in downloaded.columns.get_level_values(-1):
            try:
                return downloaded.xs(symbol, axis=1, level=-1, drop_level=True)
            except Exception:
                pass
        if symbol in downloaded.columns.get_level_values(0):
            try:
                return downloaded[symbol]
            except Exception:
                pass
        return None
    return downloaded


def scan_batch(symbols, period, interval):
    try:
        downloaded = yf.download(
            tickers=" ".join(symbols),
            period=period,
            interval=interval,
            group_by="column",
            auto_adjust=False,
            actions=False,
            prepost=False,
            threads=False,
            progress=False,
        )
    except Exception:
        return [], [{"Symbol": s, "Issue": "Provider request failed"} for s in symbols]

    found, errors = [], []
    for symbol in symbols:
        data = unpack_download(downloaded, symbol)
        if data is None or data.empty:
            errors.append({"Symbol": symbol, "Issue": "No data returned"})
            continue
        frame = indicators(data)
        if frame is None or frame.empty:
            errors.append({"Symbol": symbol, "Issue": "Insufficient usable history"})
            continue
        last = frame.iloc[-1]
        found.append({
            "Symbol": symbol,
            "Price": float(last["Close"]),
            "MFI": float(last["MFI"]) if pd.notna(last["MFI"]) else np.nan,
            "CMF": float(last["CMF"]) if pd.notna(last["CMF"]) else np.nan,
            "CHO": float(last["CHO"]) if pd.notna(last["CHO"]) else np.nan,
            "Volume Ratio": float(last["Volume Ratio"])
                if pd.notna(last["Volume Ratio"]) else np.nan,
            "Score": score(last),
            "Last bar": str(frame.index[-1]),
        })
    return found, errors


with st.sidebar:
    st.header("Automatic scan settings")
    exchanges = st.multiselect(
        "Exchanges",
        ["NASDAQ", "NYSE", "NYSE American", "NYSE Arca"],
        default=["NASDAQ", "NYSE"],
    )
    min_price = st.number_input(
        "Minimum price ($)", min_value=0.01, value=0.01, step=0.01, format="%.2f"
    )
    max_price = st.number_input(
        "Maximum price ($)", min_value=0.01, value=20.00, step=0.50, format="%.2f"
    )
    period = st.selectbox("History", ["1mo", "3mo", "6mo", "1y"], index=1)
    interval = st.selectbox("Interval", ["1d", "60m", "30m", "15m", "5m"], index=0)
    batch_size = st.select_slider("Symbols per data request", options=[20, 30, 40, 50], value=30)
    scan_limit = st.selectbox(
        "Scan coverage",
        ["All symbols in selected exchanges", "First 500 symbols", "First 1,000 symbols"],
        index=0,
    )
    start_scan = st.button("Discover and scan automatically", type="primary", use_container_width=True)

st.warning(
    "Free-data limitation: this app discovers listed symbols automatically, but Yahoo Finance "
    "does not provide a guaranteed real-time bulk feed. A full-market scan can take a long time, "
    "some symbols may return no data, and provider rate limits may interrupt a run."
)

if min_price > max_price:
    st.error("Minimum price must not exceed maximum price.")
    st.stop()

if start_scan:
    if not exchanges:
        st.error("Select at least one exchange.")
        st.stop()

    try:
        with st.spinner("Downloading the current exchange symbol directories..."):
            universe = load_us_universe()
    except Exception as exc:
        st.error(
            "Could not load the exchange symbol directory. Check the internet connection "
            f"and try again. Details: {str(exc)[:250]}"
        )
        st.stop()

    universe = universe[universe["Exchange"].isin(exchanges)].copy()
    if scan_limit == "First 500 symbols":
        universe = universe.head(500)
    elif scan_limit == "First 1,000 symbols":
        universe = universe.head(1000)

    symbols = universe["Yahoo Symbol"].tolist()
    st.write(f"Discovered **{len(symbols):,}** symbols across the selected exchanges.")
    all_rows, all_errors = [], []
    batches = [symbols[i:i + batch_size] for i in range(0, len(symbols), batch_size)]
    progress = st.progress(0.0, text="Preparing automatic scan...")
    status = st.empty()

    for idx, batch in enumerate(batches, start=1):
        status.write(f"Scanning batch {idx} of {len(batches)} ({len(batch)} symbols)...")
        rows, errors = scan_batch(batch, period, interval)
        all_rows.extend(rows)
        all_errors.extend(errors)
        progress.progress(idx / max(len(batches), 1), text=f"Completed {idx} of {len(batches)} batches")
        # Small pause to reduce request pressure on the free provider.
        time.sleep(0.4)

    progress.empty()
    status.empty()

    if all_rows:
        results = pd.DataFrame(all_rows)
        results = results[
            (results["Price"] >= min_price) & (results["Price"] <= max_price)
        ].copy()
        results = results.sort_values(
            ["Score", "Volume Ratio"], ascending=[False, False], na_position="last"
        ).reset_index(drop=True)

        st.subheader("Automatic scan results")
        st.caption(
            f"{len(results):,} symbols currently returned data and matched the "
            f"${min_price:.2f}–${max_price:.2f} price filter."
        )
        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Price": st.column_config.NumberColumn(format="$%.2f"),
                "MFI": st.column_config.NumberColumn(format="%.1f"),
                "CMF": st.column_config.NumberColumn(format="%.4f"),
                "CHO": st.column_config.NumberColumn(format="%.2f"),
                "Volume Ratio": st.column_config.NumberColumn(format="%.2fx"),
                "Score": st.column_config.NumberColumn(
                    help="Number of positive indicator conditions, from 0 to 4; not a prediction."
                ),
            },
        )
        st.download_button(
            "Download CSV",
            results.to_csv(index=False).encode("utf-8-sig"),
            "zeid_ai_v2_auto_results.csv",
            "text/csv",
        )
    else:
        st.warning("No usable market data was returned in this run.")

    st.write(f"Data issues or unavailable symbols: **{len(all_errors):,}**")
    if all_errors:
        with st.expander("View symbols with data issues"):
            st.dataframe(pd.DataFrame(all_errors), use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "MFI: 14 bars. CMF: 20 bars. CHO: EMA(3) minus EMA(10) of the accumulation/distribution "
    "line. Volume Ratio: latest bar volume divided by the prior 20-bar average. "
    "All indicators depend on the selected interval and available data."
)
st.caption(
    "Research and education only. This scanner is not a live institutional-flow detector, "
    "does not prove that large investors are buying or selling, and is not financial advice."
)import streamlit as st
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
