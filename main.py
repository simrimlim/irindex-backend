# main.py
import os
import time
from datetime import datetime, timedelta, timezone, date
from typing import Any, Dict, List, Optional, Tuple, Literal

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# ============================================================
# Config
# ============================================================
APP_VERSION = "3.0.0"

load_dotenv()
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "").strip()
POLYGON_BASE = "https://api.polygon.io"

ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

CACHE_TTL_SECONDS = 45
_cache: Dict[str, Dict[str, Any]] = {}


# ============================================================
# Cache helpers
# ============================================================
def cache_get(key: str) -> Optional[Any]:
    item = _cache.get(key)
    if not item:
        return None
    if time.time() - item["t"] > CACHE_TTL_SECONDS:
        _cache.pop(key, None)
        return None
    return item["v"]


def cache_set(key: str, value: Any) -> None:
    _cache[key] = {"t": time.time(), "v": value}


# ============================================================
# Polygon helpers
# ============================================================
def polygon_get(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not POLYGON_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="POLYGON_API_KEY missing. Put it in backend .env as POLYGON_API_KEY=...",
        )
    q = {} if params is None else dict(params)
    q["apiKey"] = POLYGON_API_KEY
    url = f"{POLYGON_BASE}{path}"
    try:
        r = requests.get(url, params=q, timeout=25)
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Polygon request failed: {e}")
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    return r.json()


def today_utc_date() -> date:
    return datetime.now(timezone.utc).date()


def ms_to_iso_utc(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


# ============================================================
# Indicators
# ============================================================
def compute_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd = ema_fast - ema_slow
    macd_signal = compute_ema(macd, signal)
    macd_hist = macd - macd_signal
    return macd, macd_signal, macd_hist


def add_indicators(
    df: pd.DataFrame,
    sma_fast: int,
    sma_slow: int,
    rsi_period: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
    also_add_common_smas: bool = True,
) -> pd.DataFrame:
    """
    Adds:
      ret_1 (bar-to-bar pct change)
      sma_{sma_fast}, sma_{sma_slow}
      optionally sma_20, sma_50 (for chart convenience)
      rsi_{rsi_period}
      macd, macd_signal, macd_hist
    """
    df = df.copy()
    df["ret_1"] = df["close"].pct_change()

    # dynamic SMAs
    df[f"sma_{sma_fast}"] = compute_sma(df["close"], sma_fast)
    df[f"sma_{sma_slow}"] = compute_sma(df["close"], sma_slow)

    if also_add_common_smas:
        if "sma_20" not in df.columns:
            df["sma_20"] = compute_sma(df["close"], 20)
        if "sma_50" not in df.columns:
            df["sma_50"] = compute_sma(df["close"], 50)

    # RSI
    df[f"rsi_{rsi_period}"] = compute_rsi(df["close"], rsi_period)

    # MACD (using provided params)
    macd, macd_sig, macd_hist = compute_macd(
        df["close"], fast=macd_fast, slow=macd_slow, signal=macd_signal
    )
    df["macd"] = macd
    df["macd_signal"] = macd_sig
    df["macd_hist"] = macd_hist

    return df


def add_intraday_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """
    VWAP computed per trading day, cumulative.
    Requires: columns date (YYYY-MM-DD), close, volume
    """
    df = df.copy()
    df["pv"] = df["close"] * df["volume"]
    df["cum_pv"] = df.groupby("date")["pv"].cumsum()
    df["cum_vol"] = df.groupby("date")["volume"].cumsum().replace(0, np.nan)
    df["vwap"] = df["cum_pv"] / df["cum_vol"]
    df.drop(columns=["pv", "cum_pv", "cum_vol"], inplace=True)
    return df


# ============================================================
# Data loaders
# ============================================================
def load_daily_bars(ticker: str, lookback_days: int) -> pd.DataFrame:
    end = today_utc_date()
    start = end - timedelta(days=lookback_days * 2)  # buffer for non-trading days
    data = polygon_get(
        f"/v2/aggs/ticker/{ticker}/range/1/day/{start.isoformat()}/{end.isoformat()}",
        params={"adjusted": "true", "sort": "asc", "limit": 50000},
    )
    rows = data.get("results") or []
    if not rows:
        raise HTTPException(status_code=404, detail=f"No daily history for {ticker}")
    df = pd.DataFrame(rows).rename(
        columns={"t": "t_ms", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    )
    df["dt"] = pd.to_datetime(df["t_ms"], unit="ms", utc=True)
    df["date"] = df["dt"].dt.date.astype(str)
    return df


def load_intraday_bars_15m(ticker: str, lookback_days: int) -> pd.DataFrame:
    end = today_utc_date()
    start = end - timedelta(days=lookback_days * 2)
    data = polygon_get(
        f"/v2/aggs/ticker/{ticker}/range/15/minute/{start.isoformat()}/{end.isoformat()}",
        params={"adjusted": "true", "sort": "asc", "limit": 50000},
    )
    rows = data.get("results") or []
    if not rows:
        raise HTTPException(status_code=404, detail=f"No intraday (15m) history for {ticker}")
    df = pd.DataFrame(rows).rename(
        columns={"t": "t_ms", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    )
    df["dt"] = pd.to_datetime(df["t_ms"], unit="ms", utc=True)
    df["date"] = df["dt"].dt.date.astype(str)
    df["time_utc"] = df["dt"].dt.strftime("%H:%M")
    # Useful for charts / IDs
    df["x"] = df["dt"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    return df


# ============================================================
# Signal logic (shared)
# ============================================================
Strategy = Literal["sma", "rsi", "macd"]
Mode = Literal["swing", "intraday"]


def _apply_trend_filter(
    curr_close: float,
    slow_sma_value: Optional[float],
    action: str,
    trend_filter: bool,
) -> bool:
    """
    A simple, consistent trend filter:
      BUY only if close >= slow_sma
      SELL only if close <= slow_sma
    If slow_sma is missing, do not block.
    """
    if not trend_filter:
        return True
    if slow_sma_value is None or (isinstance(slow_sma_value, float) and np.isnan(slow_sma_value)):
        return True
    if action == "BUY":
        return curr_close >= float(slow_sma_value)
    if action == "SELL":
        return curr_close <= float(slow_sma_value)
    return True


def generate_signal_for_last_bar(
    df: pd.DataFrame,
    strategy: Strategy,
    sma_fast: int,
    sma_slow: int,
    rsi_period: int,
    rsi_overbought: int,
    rsi_oversold: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
    trend_filter: bool,
) -> Dict[str, Any]:
    """
    Uses last two bars for crossover logic (SMA/MACD), last bar for RSI threshold.
    Requires df already has indicators added via add_indicators.
    """
    if len(df) < 3:
        raise HTTPException(status_code=400, detail="Not enough history to compute signal.")

    prev = df.iloc[-2]
    curr = df.iloc[-1]

    close_curr = float(curr["close"])
    slow_col = f"sma_{sma_slow}"
    slow_val = None
    if slow_col in df.columns:
        v = curr[slow_col]
        slow_val = None if pd.isna(v) else float(v)

    action = "HOLD"
    reason = "No signal"
    debug: Dict[str, Any] = {}

    if strategy == "sma":
        fast_col = f"sma_{sma_fast}"
        slow_col = f"sma_{sma_slow}"

        if pd.isna(prev[fast_col]) or pd.isna(prev[slow_col]) or pd.isna(curr[fast_col]) or pd.isna(curr[slow_col]):
            return {
                "action": "HOLD",
                "reason": "Insufficient SMA warm-up",
                "debug": {"warmup": True},
            }

        prev_diff = float(prev[fast_col] - prev[slow_col])
        curr_diff = float(curr[fast_col] - curr[slow_col])

        crossed_up = prev_diff <= 0 and curr_diff > 0
        crossed_down = prev_diff >= 0 and curr_diff < 0

        debug.update({"prev_diff": prev_diff, "curr_diff": curr_diff, "crossed_up": crossed_up, "crossed_down": crossed_down})

        if crossed_up:
            if _apply_trend_filter(close_curr, slow_val, "BUY", trend_filter):
                action, reason = "BUY", "Fast SMA crossed above slow SMA"
            else:
                action, reason = "HOLD", "Bullish SMA crossover, but trend filter blocked"
        elif crossed_down:
            if _apply_trend_filter(close_curr, slow_val, "SELL", trend_filter):
                action, reason = "SELL", "Fast SMA crossed below slow SMA"
            else:
                action, reason = "HOLD", "Bearish SMA crossover, but trend filter blocked"
        else:
            action, reason = "HOLD", "No SMA crossover"

    elif strategy == "rsi":
        rsi_col = f"rsi_{rsi_period}"
        rsi_val = curr.get(rsi_col, np.nan)
        rsi_f = None if pd.isna(rsi_val) else float(rsi_val)
        debug.update({"rsi": rsi_f, "oversold": rsi_oversold, "overbought": rsi_overbought})

        if rsi_f is None:
            action, reason = "HOLD", "RSI unavailable"
        elif rsi_f <= float(rsi_oversold):
            if _apply_trend_filter(close_curr, slow_val, "BUY", trend_filter):
                action, reason = "BUY", f"RSI ({rsi_f:.1f}) below oversold ({rsi_oversold})"
            else:
                action, reason = "HOLD", "RSI oversold, but trend filter blocked"
        elif rsi_f >= float(rsi_overbought):
            if _apply_trend_filter(close_curr, slow_val, "SELL", trend_filter):
                action, reason = "SELL", f"RSI ({rsi_f:.1f}) above overbought ({rsi_overbought})"
            else:
                action, reason = "HOLD", "RSI overbought, but trend filter blocked"
        else:
            action, reason = "HOLD", "RSI in neutral zone"

    elif strategy == "macd":
        # MACD crossover: macd crosses signal
        if any(pd.isna(prev[k]) for k in ["macd", "macd_signal"]) or any(pd.isna(curr[k]) for k in ["macd", "macd_signal"]):
            return {"action": "HOLD", "reason": "MACD unavailable", "debug": {"warmup": True}}

        prev_diff = float(prev["macd"] - prev["macd_signal"])
        curr_diff = float(curr["macd"] - curr["macd_signal"])
        crossed_up = prev_diff <= 0 and curr_diff > 0
        crossed_down = prev_diff >= 0 and curr_diff < 0

        debug.update({"prev_diff": prev_diff, "curr_diff": curr_diff, "crossed_up": crossed_up, "crossed_down": crossed_down})

        if crossed_up:
            if _apply_trend_filter(close_curr, slow_val, "BUY", trend_filter):
                action, reason = "BUY", "MACD crossed above signal"
            else:
                action, reason = "HOLD", "Bullish MACD crossover, but trend filter blocked"
        elif crossed_down:
            if _apply_trend_filter(close_curr, slow_val, "SELL", trend_filter):
                action, reason = "SELL", "MACD crossed below signal"
            else:
                action, reason = "HOLD", "Bearish MACD crossover, but trend filter blocked"
        else:
            action, reason = "HOLD", "No MACD crossover"

    return {"action": action, "reason": reason, "debug": debug}


def reliability_scan(
    df: pd.DataFrame,
    mode: Mode,
    strategy: Strategy,
    horizon: int,
    sma_fast: int,
    sma_slow: int,
    rsi_period: int,
    rsi_overbought: int,
    rsi_oversold: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
    trend_filter: bool,
) -> Dict[str, Any]:
    """
    Reliability:
      - We scan bar-by-bar and record BUY/SELL events (HOLD ignored)
      - A signal "wins" if directional forward return after `horizon` bars matches the action direction.
        BUY win  => fwd_ret > 0
        SELL win => fwd_ret < 0
    """
    if horizon < 1:
        raise HTTPException(status_code=400, detail="horizon must be >= 1")
    if len(df) < horizon + 5:
        raise HTTPException(status_code=400, detail="Not enough data for reliability window.")

    signals: List[Dict[str, Any]] = []

    # Need at least 2 bars to evaluate SMA/MACD crossovers at each i, so start at i=2
    for i in range(2, len(df) - horizon):
        window = df.iloc[: i + 1].copy()
        prev = window.iloc[-2]
        curr = window.iloc[-1]

        # Use same logic but on this point-in-time state
        # (df already includes indicators for all bars; we just read row values)
        curr_close = float(curr["close"])

        slow_col = f"sma_{sma_slow}"
        slow_val = None
        if slow_col in window.columns:
            v = curr[slow_col]
            slow_val = None if pd.isna(v) else float(v)

        action = "HOLD"
        if strategy == "sma":
            fast_col = f"sma_{sma_fast}"
            slow_col = f"sma_{sma_slow}"
            if any(pd.isna(prev[c]) for c in [fast_col, slow_col]) or any(pd.isna(curr[c]) for c in [fast_col, slow_col]):
                continue
            prev_diff = float(prev[fast_col] - prev[slow_col])
            curr_diff = float(curr[fast_col] - curr[slow_col])
            crossed_up = prev_diff <= 0 and curr_diff > 0
            crossed_down = prev_diff >= 0 and curr_diff < 0
            if crossed_up:
                action = "BUY"
            elif crossed_down:
                action = "SELL"

        elif strategy == "rsi":
            rsi_col = f"rsi_{rsi_period}"
            rsi_val = curr.get(rsi_col, np.nan)
            if pd.isna(rsi_val):
                continue
            rsi_f = float(rsi_val)
            if rsi_f <= float(rsi_oversold):
                action = "BUY"
            elif rsi_f >= float(rsi_overbought):
                action = "SELL"
            else:
                action = "HOLD"

        elif strategy == "macd":
            if any(pd.isna(prev[k]) for k in ["macd", "macd_signal"]) or any(pd.isna(curr[k]) for k in ["macd", "macd_signal"]):
                continue
            prev_diff = float(prev["macd"] - prev["macd_signal"])
            curr_diff = float(curr["macd"] - curr["macd_signal"])
            crossed_up = prev_diff <= 0 and curr_diff > 0
            crossed_down = prev_diff >= 0 and curr_diff < 0
            if crossed_up:
                action = "BUY"
            elif crossed_down:
                action = "SELL"

        if action == "HOLD":
            continue

        if not _apply_trend_filter(curr_close, slow_val, action, trend_filter):
            continue

        entry = curr_close
        future = float(df.iloc[i + horizon]["close"])
        fwd_ret = (future - entry) / entry

        win = (fwd_ret > 0) if action == "BUY" else (fwd_ret < 0)

        label = str(curr["date"])
        # For intraday, prefer datetime label if present
        if mode == "intraday":
            if "x" in df.columns:
                label = str(curr.get("x") or label)

        signals.append(
            {
                "date": label,
                "action": action,
                "fwd_return": float(fwd_ret),
                "win": bool(win),
            }
        )

    if not signals:
        return {
            "n_signals": 0,
            "win_rate": None,
            "avg_return": None,
            "message": "No qualifying historical signals",
        }

    n = len(signals)
    wins = sum(1 for s in signals if s["win"])
    win_rate = wins / n
    avg_ret = float(np.mean([s["fwd_return"] for s in signals]))

    return {
        "n_signals": n,
        "win_rate": float(win_rate),
        "avg_return": float(avg_ret),
    }


def backtest_hold_for_horizon(
    df: pd.DataFrame,
    mode: Mode,
    strategy: Strategy,
    horizon: int,
    sma_fast: int,
    sma_slow: int,
    rsi_period: int,
    rsi_overbought: int,
    rsi_oversold: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
    trend_filter: bool,
) -> Dict[str, Any]:
    """
    Backtest: non-overlapping "hold-for-horizon" trades.
      - When a BUY/SELL signal triggers at i, we open that direction
      - We close at i+horizon
      - We update equity at the exit bar (multiplicative)
      - Then continue scanning from i+horizon (non-overlapping)
    Returns:
      - n_trades, win_rate, avg_trade_return
      - equity curve as {x, equity}
      - trades as [{date, action, ret}]
    """
    if horizon < 1:
        raise HTTPException(status_code=400, detail="horizon must be >= 1")
    if len(df) < horizon + 10:
        raise HTTPException(status_code=400, detail="Not enough data for backtest window.")

    equity = 1.0
    equity_curve: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []

    def _label_row(r: pd.Series) -> str:
        if mode == "intraday":
            return str(r.get("x") or r.get("dt") or r.get("date"))
        return str(r.get("date"))

    i = 2
    # Start equity curve at all points (we’ll fill per bar; equity changes at exits)
    while i < len(df):
        row = df.iloc[i]
        equity_curve.append({"x": _label_row(row), "equity": float(equity)})

        # cannot open a trade if we can't exit within horizon
        if i + horizon >= len(df):
            break

        # Determine signal at i using last two bars (and RSI threshold if RSI)
        prev = df.iloc[i - 1]
        curr = df.iloc[i]
        curr_close = float(curr["close"])

        slow_col = f"sma_{sma_slow}"
        slow_val = None
        if slow_col in df.columns:
            v = curr[slow_col]
            slow_val = None if pd.isna(v) else float(v)

        action = "HOLD"

        if strategy == "sma":
            fast_col = f"sma_{sma_fast}"
            slow_col = f"sma_{sma_slow}"
            if any(pd.isna(prev[c]) for c in [fast_col, slow_col]) or any(pd.isna(curr[c]) for c in [fast_col, slow_col]):
                i += 1
                continue
            prev_diff = float(prev[fast_col] - prev[slow_col])
            curr_diff = float(curr[fast_col] - curr[slow_col])
            crossed_up = prev_diff <= 0 and curr_diff > 0
            crossed_down = prev_diff >= 0 and curr_diff < 0
            if crossed_up:
                action = "BUY"
            elif crossed_down:
                action = "SELL"

        elif strategy == "rsi":
            rsi_col = f"rsi_{rsi_period}"
            rsi_val = curr.get(rsi_col, np.nan)
            if pd.isna(rsi_val):
                i += 1
                continue
            rsi_f = float(rsi_val)
            if rsi_f <= float(rsi_oversold):
                action = "BUY"
            elif rsi_f >= float(rsi_overbought):
                action = "SELL"
            else:
                action = "HOLD"

        elif strategy == "macd":
            if any(pd.isna(prev[k]) for k in ["macd", "macd_signal"]) or any(pd.isna(curr[k]) for k in ["macd", "macd_signal"]):
                i += 1
                continue
            prev_diff = float(prev["macd"] - prev["macd_signal"])
            curr_diff = float(curr["macd"] - curr["macd_signal"])
            crossed_up = prev_diff <= 0 and curr_diff > 0
            crossed_down = prev_diff >= 0 and curr_diff < 0
            if crossed_up:
                action = "BUY"
            elif crossed_down:
                action = "SELL"

        if action == "HOLD":
            i += 1
            continue

        if not _apply_trend_filter(curr_close, slow_val, action, trend_filter):
            i += 1
            continue

        entry = curr_close
        exit_px = float(df.iloc[i + horizon]["close"])
        raw_ret = (exit_px - entry) / entry
        direction = 1.0 if action == "BUY" else -1.0
        trade_ret = float(direction * raw_ret)

        equity *= (1.0 + trade_ret)

        trades.append({"date": _label_row(curr), "action": action, "ret": trade_ret})

        # Jump to after the holding period (non-overlapping)
        i = i + horizon
        equity_curve.append({"x": _label_row(df.iloc[i]), "equity": float(equity)})

        i += 1

    n = len(trades)
    win_rate = None
    avg_trade_return = None
    if n > 0:
        win_rate = float(sum(1 for t in trades if t["ret"] > 0) / n)
        avg_trade_return = float(np.mean([t["ret"] for t in trades]))

    # Ensure curve is not empty
    if not equity_curve and len(df) > 0:
        equity_curve = [{"x": str(df.iloc[0].get("date")), "equity": 1.0}]

    return {
        "n_trades": n,
        "win_rate": win_rate,
        "avg_trade_return": avg_trade_return,
        "equity": equity_curve,
        "trades": trades,
    }


# ============================================================
# App
# ============================================================
app = FastAPI(title="IR Index Backend", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Core routes
# ============================================================
@app.get("/health")
def health():
    return {"ok": True}


@app.get("/config")
def config():
    return {
        "version": APP_VERSION,
        "polygon_key_loaded": bool(POLYGON_API_KEY),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
        "allowed_origins": ALLOWED_ORIGINS,
    }


@app.get("/price/{ticker}")
def price(ticker: str):
    t = ticker.upper().strip()
    ck = f"price:{t}"
    cached = cache_get(ck)
    if cached is not None:
        return cached

    data = polygon_get(f"/v2/aggs/ticker/{t}/prev", params={"adjusted": "true"})
    results = data.get("results") or []
    if not results:
        raise HTTPException(status_code=404, detail=f"No prev-day bar for {t}")

    bar = results[0]
    resp = {
        "ticker": t,
        "t_ms": bar.get("t"),
        "t_iso_utc": ms_to_iso_utc(bar.get("t")),
        "open": bar.get("o"),
        "high": bar.get("h"),
        "low": bar.get("l"),
        "close": bar.get("c"),
        "volume": bar.get("v"),
    }
    cache_set(ck, resp)
    return resp


@app.get("/history/{ticker}")
def history(ticker: str, days: int = Query(120, ge=30, le=3000)):
    t = ticker.upper().strip()
    ck = f"hist:{t}:{days}"
    cached = cache_get(ck)
    if cached is not None:
        return cached

    df = load_daily_bars(t, lookback_days=days)
    results = df[["t_ms", "open", "high", "low", "close", "volume", "date"]].to_dict(orient="records")
    resp = {"ticker": t, "count": len(results), "results": results}
    cache_set(ck, resp)
    return resp


# ============================================================
# Swing endpoints (daily)
# ============================================================
@app.get("/analyze/{ticker}")
def analyze(
    ticker: str,
    days: int = Query(180, ge=60, le=3000),
    series_points: int = Query(300, ge=30, le=2000),

    # unified query params (frontend buildQuery)
    strategy: Strategy = Query("sma"),
    horizon: int = Query(5, ge=1, le=60),  # not used here, but accepted for consistency
    trend_filter: bool = Query(True),

    sma_fast: int = Query(20, ge=2, le=300),
    sma_slow: int = Query(50, ge=2, le=600),

    rsi_period: int = Query(14, ge=2, le=100),
    rsi_overbought: int = Query(70, ge=50, le=99),
    rsi_oversold: int = Query(30, ge=1, le=50),

    macd_fast: int = Query(12, ge=2, le=50),
    macd_slow: int = Query(26, ge=3, le=100),
    macd_signal: int = Query(9, ge=2, le=50),
):
    t = ticker.upper().strip()
    df = load_daily_bars(t, lookback_days=days)
    df = add_indicators(
        df,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        also_add_common_smas=True,
    )

    df_tail = df.tail(series_points).copy()

    latest = df.iloc[-1]
    ret_1 = None if pd.isna(latest["ret_1"]) else float(latest["ret_1"])
    latest_obj: Dict[str, Any] = {
        "date": str(latest["date"]),
        "close": float(latest["close"]),
        # keep both for frontend compatibility
        "ret_1": ret_1,
        "ret_1d": ret_1,
        f"sma_{sma_fast}": None if pd.isna(latest[f"sma_{sma_fast}"]) else float(latest[f"sma_{sma_fast}"]),
        f"sma_{sma_slow}": None if pd.isna(latest[f"sma_{sma_slow}"]) else float(latest[f"sma_{sma_slow}"]),
        "sma_20": None if pd.isna(latest.get("sma_20", np.nan)) else float(latest["sma_20"]),
        "sma_50": None if pd.isna(latest.get("sma_50", np.nan)) else float(latest["sma_50"]),
        f"rsi_{rsi_period}": None if pd.isna(latest[f"rsi_{rsi_period}"]) else float(latest[f"rsi_{rsi_period}"]),
        "macd": None if pd.isna(latest["macd"]) else float(latest["macd"]),
        "macd_signal": None if pd.isna(latest["macd_signal"]) else float(latest["macd_signal"]),
        "macd_hist": None if pd.isna(latest["macd_hist"]) else float(latest["macd_hist"]),
    }

    # Series: include a superset of commonly charted fields
    series_cols = [
        "date",
        "close",
        "ret_1",
        f"sma_{sma_fast}",
        f"sma_{sma_slow}",
        "sma_20",
        "sma_50",
        f"rsi_{rsi_period}",
        "macd",
        "macd_signal",
        "macd_hist",
    ]

    series: List[Dict[str, Any]] = []
    for _, r in df_tail.iterrows():
        obj: Dict[str, Any] = {"date": str(r["date"]), "close": float(r["close"])}
        for c in series_cols:
            if c in ("date", "close"):
                continue
            val = r.get(c, np.nan)
            obj[c] = None if pd.isna(val) else float(val)
        series.append(obj)

    return {
        "ticker": t,
        "window_days": days,
        "params": {
            "days": days,
            "series_points": series_points,
            "strategy": strategy,
            "horizon": horizon,
            "trend_filter": trend_filter,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "rsi_period": rsi_period,
            "rsi_overbought": rsi_overbought,
            "rsi_oversold": rsi_oversold,
            "macd_fast": macd_fast,
            "macd_slow": macd_slow,
            "macd_signal": macd_signal,
        },
        "latest": latest_obj,
        "series": series,
    }


@app.get("/signal/{ticker}")
def signal(
    ticker: str,
    days: int = Query(250, ge=60, le=3000),

    strategy: Strategy = Query("sma"),
    horizon: int = Query(5, ge=1, le=60),  # accepted for consistency
    trend_filter: bool = Query(True),

    sma_fast: int = Query(20, ge=2, le=300),
    sma_slow: int = Query(50, ge=2, le=600),

    rsi_period: int = Query(14, ge=2, le=100),
    rsi_overbought: int = Query(70, ge=50, le=99),
    rsi_oversold: int = Query(30, ge=1, le=50),

    macd_fast: int = Query(12, ge=2, le=50),
    macd_slow: int = Query(26, ge=3, le=100),
    macd_signal: int = Query(9, ge=2, le=50),
):
    t = ticker.upper().strip()
    df = load_daily_bars(t, lookback_days=days)
    df = add_indicators(
        df,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        also_add_common_smas=True,
    )

    out = generate_signal_for_last_bar(
        df=df,
        strategy=strategy,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        rsi_overbought=rsi_overbought,
        rsi_oversold=rsi_oversold,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        trend_filter=trend_filter,
    )

    curr = df.iloc[-1]
    return {
        "ticker": t,
        "date": str(curr["date"]),
        "action": out["action"],
        "reason": out["reason"],
        "params": {
            "days": days,
            "strategy": strategy,
            "horizon": horizon,
            "trend_filter": trend_filter,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "rsi_period": rsi_period,
            "rsi_overbought": rsi_overbought,
            "rsi_oversold": rsi_oversold,
            "macd_fast": macd_fast,
            "macd_slow": macd_slow,
            "macd_signal": macd_signal,
        },
        "debug": out.get("debug") or {},
    }


@app.get("/reliability/{ticker}")
def reliability(
    ticker: str,
    lookback_days: int = Query(500, ge=100, le=3000),
    horizon: int = Query(5, ge=1, le=60),

    strategy: Strategy = Query("sma"),
    trend_filter: bool = Query(True),

    sma_fast: int = Query(20, ge=2, le=300),
    sma_slow: int = Query(50, ge=2, le=600),

    rsi_period: int = Query(14, ge=2, le=100),
    rsi_overbought: int = Query(70, ge=50, le=99),
    rsi_oversold: int = Query(30, ge=1, le=50),

    macd_fast: int = Query(12, ge=2, le=50),
    macd_slow: int = Query(26, ge=3, le=100),
    macd_signal: int = Query(9, ge=2, le=50),
):
    """
    Daily reliability:
      BUY win  if forward return > 0 after horizon days
      SELL win if forward return < 0 after horizon days
    """
    t = ticker.upper().strip()
    df = load_daily_bars(t, lookback_days=lookback_days)
    df = add_indicators(
        df,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        also_add_common_smas=True,
    )

    stats = reliability_scan(
        df=df,
        mode="swing",
        strategy=strategy,
        horizon=horizon,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        rsi_overbought=rsi_overbought,
        rsi_oversold=rsi_oversold,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        trend_filter=trend_filter,
    )

    return {
        "ticker": t,
        "horizon_days": horizon,
        "params": {
            "lookback_days": lookback_days,
            "strategy": strategy,
            "trend_filter": trend_filter,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "rsi_period": rsi_period,
            "rsi_overbought": rsi_overbought,
            "rsi_oversold": rsi_oversold,
            "macd_fast": macd_fast,
            "macd_slow": macd_slow,
            "macd_signal": macd_signal,
        },
        **stats,
    }


# ============================================================
# Intraday endpoints (15-minute)
# ============================================================
@app.get("/intraday/history/{ticker}")
def intraday_history(ticker: str, days: int = Query(20, ge=1, le=120)):
    t = ticker.upper().strip()
    df = load_intraday_bars_15m(t, lookback_days=days)
    results = df[["t_ms", "open", "high", "low", "close", "volume", "date", "time_utc", "x"]].to_dict(orient="records")
    return {"ticker": t, "count": len(results), "results": results}


@app.get("/intraday/analyze/{ticker}")
def intraday_analyze(
    ticker: str,
    days: int = Query(20, ge=1, le=120),
    series_points: int = Query(300, ge=50, le=2000),

    # unified query params (accepted even if not all are used)
    strategy: Strategy = Query("sma"),
    horizon: int = Query(5, ge=1, le=60),
    trend_filter: bool = Query(True),

    sma_fast: int = Query(20, ge=2, le=300),
    sma_slow: int = Query(50, ge=2, le=600),

    rsi_period: int = Query(14, ge=2, le=100),
    rsi_overbought: int = Query(70, ge=50, le=99),
    rsi_oversold: int = Query(30, ge=1, le=50),

    macd_fast: int = Query(12, ge=2, le=50),
    macd_slow: int = Query(26, ge=3, le=100),
    macd_signal: int = Query(9, ge=2, le=50),
):
    t = ticker.upper().strip()
    df = load_intraday_bars_15m(t, lookback_days=days)

    # Indicators (intraday)
    df = add_intraday_vwap(df)
    df = add_indicators(
        df,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        also_add_common_smas=True,
    )

    df_tail = df.tail(series_points).copy()
    latest = df.iloc[-1]

    ret_1 = None if pd.isna(latest["ret_1"]) else float(latest["ret_1"])
    latest_obj = {
        "date": str(latest["date"]),
        "time_utc": str(latest["time_utc"]),
        "x": str(latest["x"]),
        "close": float(latest["close"]),
        "vwap": None if pd.isna(latest.get("vwap", np.nan)) else float(latest["vwap"]),
        "ret_1": ret_1,
        "ret_1d": ret_1,  # keep alias for frontend convenience
        f"sma_{sma_fast}": None if pd.isna(latest[f"sma_{sma_fast}"]) else float(latest[f"sma_{sma_fast}"]),
        f"sma_{sma_slow}": None if pd.isna(latest[f"sma_{sma_slow}"]) else float(latest[f"sma_{sma_slow}"]),
        "sma_20": None if pd.isna(latest.get("sma_20", np.nan)) else float(latest["sma_20"]),
        "sma_50": None if pd.isna(latest.get("sma_50", np.nan)) else float(latest["sma_50"]),
        f"rsi_{rsi_period}": None if pd.isna(latest[f"rsi_{rsi_period}"]) else float(latest[f"rsi_{rsi_period}"]),
        "macd": None if pd.isna(latest["macd"]) else float(latest["macd"]),
        "macd_signal": None if pd.isna(latest["macd_signal"]) else float(latest["macd_signal"]),
        "macd_hist": None if pd.isna(latest["macd_hist"]) else float(latest["macd_hist"]),
    }

    series_cols = [
        "x",
        "date",
        "time_utc",
        "close",
        "vwap",
        "ret_1",
        f"sma_{sma_fast}",
        f"sma_{sma_slow}",
        "sma_20",
        "sma_50",
        f"rsi_{rsi_period}",
        "macd",
        "macd_signal",
        "macd_hist",
    ]

    series: List[Dict[str, Any]] = []
    for _, r in df_tail.iterrows():
        obj: Dict[str, Any] = {
            "x": str(r.get("x") or ""),
            "date": str(r["date"]),
            "time_utc": str(r["time_utc"]),
            "close": float(r["close"]),
        }
        for c in series_cols:
            if c in ("x", "date", "time_utc", "close"):
                continue
            val = r.get(c, np.nan)
            obj[c] = None if pd.isna(val) else float(val)
        series.append(obj)

    return {
        "ticker": t,
        "mode": "intraday_15m",
        "params": {
            "days": days,
            "series_points": series_points,
            "strategy": strategy,
            "horizon": horizon,
            "trend_filter": trend_filter,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "rsi_period": rsi_period,
            "rsi_overbought": rsi_overbought,
            "rsi_oversold": rsi_oversold,
            "macd_fast": macd_fast,
            "macd_slow": macd_slow,
            "macd_signal": macd_signal,
        },
        "latest": latest_obj,
        "series": series,
    }


@app.get("/intraday/signal/{ticker}")
def intraday_signal(
    ticker: str,
    days: int = Query(20, ge=1, le=120),

    strategy: Strategy = Query("sma"),
    horizon: int = Query(5, ge=1, le=60),
    trend_filter: bool = Query(True),

    sma_fast: int = Query(20, ge=2, le=300),
    sma_slow: int = Query(50, ge=2, le=600),

    rsi_period: int = Query(14, ge=2, le=100),
    rsi_overbought: int = Query(70, ge=50, le=99),
    rsi_oversold: int = Query(30, ge=1, le=50),

    macd_fast: int = Query(12, ge=2, le=50),
    macd_slow: int = Query(26, ge=3, le=100),
    macd_signal: int = Query(9, ge=2, le=50),
):
    t = ticker.upper().strip()
    df = load_intraday_bars_15m(t, lookback_days=days)
    df = add_intraday_vwap(df)
    df = add_indicators(
        df,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        also_add_common_smas=True,
    )

    out = generate_signal_for_last_bar(
        df=df,
        strategy=strategy,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        rsi_overbought=rsi_overbought,
        rsi_oversold=rsi_oversold,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        trend_filter=trend_filter,
    )

    curr = df.iloc[-1]
    return {
        "ticker": t,
        "date": str(curr.get("x") or curr["date"]),
        "action": out["action"],
        "reason": out["reason"],
        "params": {
            "days": days,
            "strategy": strategy,
            "horizon": horizon,
            "trend_filter": trend_filter,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "rsi_period": rsi_period,
            "rsi_overbought": rsi_overbought,
            "rsi_oversold": rsi_oversold,
            "macd_fast": macd_fast,
            "macd_slow": macd_slow,
            "macd_signal": macd_signal,
        },
        "debug": out.get("debug") or {},
    }


@app.get("/intraday/reliability/{ticker}")
def intraday_reliability(
    ticker: str,
    lookback_days: int = Query(30, ge=1, le=120),
    horizon: int = Query(5, ge=1, le=60),

    strategy: Strategy = Query("sma"),
    trend_filter: bool = Query(True),

    sma_fast: int = Query(20, ge=2, le=300),
    sma_slow: int = Query(50, ge=2, le=600),

    rsi_period: int = Query(14, ge=2, le=100),
    rsi_overbought: int = Query(70, ge=50, le=99),
    rsi_oversold: int = Query(30, ge=1, le=50),

    macd_fast: int = Query(12, ge=2, le=50),
    macd_slow: int = Query(26, ge=3, le=100),
    macd_signal: int = Query(9, ge=2, le=50),
):
    """
    Intraday reliability:
      - horizon is interpreted as number of 15m bars (frontend uses 5/10/20)
      - We keep the field name "horizon_days" for frontend compatibility, but it's bars here.
    """
    t = ticker.upper().strip()
    df = load_intraday_bars_15m(t, lookback_days=lookback_days)
    df = add_intraday_vwap(df)
    df = add_indicators(
        df,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        also_add_common_smas=True,
    )

    stats = reliability_scan(
        df=df,
        mode="intraday",
        strategy=strategy,
        horizon=horizon,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        rsi_overbought=rsi_overbought,
        rsi_oversold=rsi_oversold,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        trend_filter=trend_filter,
    )

    return {
        "ticker": t,
        "horizon_days": horizon,  # kept for frontend shape
        "horizon_bars": horizon,
        "params": {
            "lookback_days": lookback_days,
            "strategy": strategy,
            "trend_filter": trend_filter,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "rsi_period": rsi_period,
            "rsi_overbought": rsi_overbought,
            "rsi_oversold": rsi_oversold,
            "macd_fast": macd_fast,
            "macd_slow": macd_slow,
            "macd_signal": macd_signal,
        },
        **stats,
    }


# ============================================================
# Unified Backtest endpoint (frontend expects /backtest/{ticker})
# ============================================================
@app.get("/backtest/{ticker}")
def backtest(
    ticker: str,
    mode: Mode = Query("swing"),
    strategy: Strategy = Query("sma"),
    horizon: int = Query(5, ge=1, le=60),
    lookback_days: int = Query(500, ge=60, le=5000),
    trend_filter: bool = Query(True),

    sma_fast: int = Query(20, ge=2, le=300),
    sma_slow: int = Query(50, ge=2, le=600),

    rsi_period: int = Query(14, ge=2, le=100),
    rsi_overbought: int = Query(70, ge=50, le=99),
    rsi_oversold: int = Query(30, ge=1, le=50),

    macd_fast: int = Query(12, ge=2, le=50),
    macd_slow: int = Query(26, ge=3, le=100),
    macd_signal: int = Query(9, ge=2, le=50),
):
    t = ticker.upper().strip()

    if mode == "swing":
        df = load_daily_bars(t, lookback_days=lookback_days)
        df = add_indicators(
            df,
            sma_fast=sma_fast,
            sma_slow=sma_slow,
            rsi_period=rsi_period,
            macd_fast=macd_fast,
            macd_slow=macd_slow,
            macd_signal=macd_signal,
            also_add_common_smas=True,
        )
        bt = backtest_hold_for_horizon(
            df=df,
            mode="swing",
            strategy=strategy,
            horizon=horizon,
            sma_fast=sma_fast,
            sma_slow=sma_slow,
            rsi_period=rsi_period,
            rsi_overbought=rsi_overbought,
            rsi_oversold=rsi_oversold,
            macd_fast=macd_fast,
            macd_slow=macd_slow,
            macd_signal=macd_signal,
            trend_filter=trend_filter,
        )
        return {
            "ticker": t,
            "mode": "swing",
            "strategy": strategy,
            "horizon": horizon,
            "lookback_days": lookback_days,
            **bt,
        }

    # intraday
    df = load_intraday_bars_15m(t, lookback_days=lookback_days)
    df = add_intraday_vwap(df)
    df = add_indicators(
        df,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        also_add_common_smas=True,
    )
    bt = backtest_hold_for_horizon(
        df=df,
        mode="intraday",
        strategy=strategy,
        horizon=horizon,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi_period=rsi_period,
        rsi_overbought=rsi_overbought,
        rsi_oversold=rsi_oversold,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        trend_filter=trend_filter,
    )
    return {
        "ticker": t,
        "mode": "intraday",
        "strategy": strategy,
        "horizon": horizon,
        "lookback_days": lookback_days,
        **bt,
    }

