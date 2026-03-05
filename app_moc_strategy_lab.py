from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from backtest_soxl_last30min_moc_yearly import assign_modes
from util.rsi_calculator import calculate_rsi_wilder

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw data_min price"
RAW_XLSX_DIR = RAW_DIR / "raw data_min price"
SOXL_CSV = RAW_DIR / "soxl_last30min_ver2_updated.csv"
OUT_DIR = ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)
SAVED_PARAM_PATH = OUT_DIR / "ui_saved_moc_params.json"

DEFAULT_SYMBOLS = ["SOXL", "SOXS", "USD", "TQQQ", "QLD", "TECL", "UPRO", "SPXL"]
PRESETS = {
    "Baseline (-2,+4)": (-2.0, 4.0),
    "SOXL opt (-1.7,+2.3)": (-1.7, 2.3),
    "SOXL maxret25 (-0.3,+3.7)": (-0.3, 3.7),
    "SOXS opt (-4.4,+0.4)": (-4.4, 0.4),
    "SOXS maxret25 (-4.4,-2.0)": (-4.4, -2.0),
    "USD weighted25 (+0.1,+5.9)": (0.1, 5.9),
    "USD maxret25 (+0.1,+2.8)": (0.1, 2.8),
}

REG30 = {"09:30", "10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00", "14:30", "15:00", "15:30"}
REG1H = {"09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"}
LAST_OK = {"15:30", "12:30"}


def floor2(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0) / 100.0


def flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return df


@st.cache_data(ttl=3600)
def fx_usdkrw() -> float:
    try:
        d = yf.download("USDKRW=X", period="5d", interval="1d", auto_adjust=False, progress=False)
        d = flatten_cols(d)
        if len(d):
            return float(d["Close"].dropna().iloc[-1])
    except Exception:
        pass
    return 1400.0


@st.cache_data(ttl=3600)
def qqq_rsi_df() -> pd.DataFrame:
    q = yf.download("QQQ", period="max", interval="1d", auto_adjust=False, progress=False)
    q = flatten_cols(q).reset_index()
    dc = "Date" if "Date" in q.columns else "index"
    q["Date"] = pd.to_datetime(q[dc]).dt.normalize()
    q["Close"] = pd.to_numeric(q["Close"], errors="coerce")
    q = q.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    weekly = q.set_index("Date")["Close"].resample("W-FRI").last().dropna()
    rsi = calculate_rsi_wilder(weekly, period=14)
    return pd.DataFrame({"week_end": rsi.index, "rsi": rsi.values})


@st.cache_data(ttl=1800)
def yahoo_daily(symbol: str) -> pd.DataFrame:
    d = yf.download(symbol, period="max", interval="1d", auto_adjust=False, progress=False)
    d = flatten_cols(d).reset_index()
    dc = "Date" if "Date" in d.columns else "index"
    d["Date"] = pd.to_datetime(d[dc]).dt.normalize()
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[[c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in d.columns]]
    d = d.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    d = d.rename(columns={"Open": "entry_open", "Close": "close_moc", "High": "high", "Low": "low", "Volume": "volume"})
    return d


@st.cache_data(ttl=1800)
def yahoo_entry_30m(symbol: str) -> pd.DataFrame:
    b = yf.download(symbol, period="730d", interval="1h", auto_adjust=False, prepost=False, progress=False)
    b = flatten_cols(b)
    if b.empty:
        return pd.DataFrame(columns=["Date", "entry_30m"])
    b = b.reset_index()
    dc = "Datetime" if "Datetime" in b.columns else "index"
    b[dc] = pd.to_datetime(b[dc], utc=True, errors="coerce")
    b = b.dropna(subset=[dc]).copy()
    b["dt_et"] = b[dc].dt.tz_convert("America/New_York")
    b["Date"] = b["dt_et"].dt.tz_localize(None).dt.normalize()
    b["hhmm"] = b["dt_et"].dt.strftime("%H:%M")
    b["Open"] = pd.to_numeric(b["Open"], errors="coerce")
    b = b.dropna(subset=["Open"]) 
    b = b[b["hhmm"].isin(REG1H)]
    rows = []
    for dt, g in b.groupby("Date"):
        g = g.sort_values("dt_et")
        if len(g) < 4:
            continue
        last = g.iloc[-1]
        if str(last["hhmm"]) not in LAST_OK:
            continue
        rows.append({"Date": dt, "entry_30m": float(last["Open"])})
    if not rows:
        return pd.DataFrame(columns=["Date", "entry_30m"])
    return pd.DataFrame(rows).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)


def find_xlsx(symbol: str) -> Optional[Path]:
    if not RAW_XLSX_DIR.exists():
        return None
    sym = symbol.upper()
    pat = re.compile(rf"(?<![A-Z]){re.escape(sym)}(?![A-Z])")
    cands = sorted(RAW_XLSX_DIR.glob("*.xlsx"))
    hit = []
    for p in cands:
        n = p.stem.upper()
        if "30M" not in n:
            continue
        if pat.search(n):
            hit.append(p)
    if not hit:
        return None
    return sorted(hit, key=lambda x: ("(1)" in x.stem, len(x.stem), x.stem))[0]


@st.cache_data(ttl=1800)
def local_soxl_csv() -> pd.DataFrame:
    if not SOXL_CSV.exists():
        return pd.DataFrame(columns=["Date", "entry_open", "entry_30m", "close_moc", "high", "low"])
    d = pd.read_csv(SOXL_CSV)
    d["Date"] = pd.to_datetime(d["Date"]).dt.normalize()
    d["entry_open"] = pd.to_numeric(d.get("open"), errors="coerce")
    d["entry_30m"] = pd.to_numeric(d.get("30min open"), errors="coerce")
    d["close_moc"] = pd.to_numeric(d.get("close"), errors="coerce")
    d["high"] = pd.to_numeric(d.get("high"), errors="coerce")
    d["low"] = pd.to_numeric(d.get("low"), errors="coerce")
    d = d[["Date", "entry_open", "entry_30m", "close_moc", "high", "low"]]
    return d.dropna(subset=["Date", "close_moc"]).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)


@st.cache_data(ttl=1800)
def local_symbol_xlsx(symbol: str) -> pd.DataFrame:
    p = find_xlsx(symbol)
    if p is None:
        return pd.DataFrame(columns=["Date", "entry_open", "entry_30m", "close_moc"])
    raw = pd.read_excel(p, sheet_name=0, header=None)
    intr = raw[[9, 11, 14]].copy()
    intr.columns = ["dt", "open", "close"]
    intr["dt"] = intr["dt"].astype(str)
    intr = intr[intr["dt"].str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", na=False)]
    if intr.empty:
        return pd.DataFrame(columns=["Date", "entry_open", "entry_30m", "close_moc"])
    intr["dt"] = pd.to_datetime(intr["dt"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    intr["open"] = pd.to_numeric(intr["open"], errors="coerce")
    intr["close"] = pd.to_numeric(intr["close"], errors="coerce")
    intr = intr.dropna(subset=["dt", "open", "close"]).copy()
    intr["dt"] = intr["dt"].dt.tz_localize("UTC")
    intr["dt_et"] = intr["dt"].dt.tz_convert("America/New_York")
    intr["Date"] = intr["dt_et"].dt.tz_localize(None).dt.normalize()
    intr["hhmm"] = intr["dt_et"].dt.strftime("%H:%M")
    intr = intr[intr["hhmm"].isin(REG30)]
    rows = []
    for dt, g in intr.groupby("Date"):
        g = g.sort_values("dt_et")
        if len(g) < 7:
            continue
        first = g.iloc[0]
        last = g.iloc[-1]
        if str(last["hhmm"]) not in LAST_OK:
            continue
        rows.append({"Date": dt, "entry_open": float(first["open"]), "entry_30m": float(last["open"]), "close_moc": float(last["close"])})
    if not rows:
        return pd.DataFrame(columns=["Date", "entry_open", "entry_30m", "close_moc"])
    return pd.DataFrame(rows).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)

def merge_auto(symbol: str, local_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    d1 = yahoo_daily(symbol)
    e30 = yahoo_entry_30m(symbol)
    y = d1.merge(e30, on="Date", how="left").sort_values("Date").reset_index(drop=True)
    if local_df.empty:
        meta = {
            "source": "yahoo_only",
            "period_start": y["Date"].min().date().isoformat() if len(y) else "",
            "period_end": y["Date"].max().date().isoformat() if len(y) else "",
            "local_rows": 0,
            "yahoo_rows": int(len(y)),
            "merged_rows": int(len(y)),
        }
        return y, meta

    loc = local_df.copy().sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    for c in ["entry_open", "entry_30m", "close_moc", "high", "low"]:
        if c not in loc.columns:
            loc[c] = np.nan
    loc_max = loc["Date"].max()
    y_new = y[y["Date"] > loc_max].copy()
    for c in ["entry_open", "entry_30m", "close_moc", "high", "low"]:
        if c not in y_new.columns:
            y_new[c] = np.nan

    m = pd.concat([loc[["Date", "entry_open", "entry_30m", "close_moc", "high", "low"]], y_new[["Date", "entry_open", "entry_30m", "close_moc", "high", "low"]]], ignore_index=True)
    m = m.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    meta = {
        "source": "auto_local_plus_yahoo",
        "period_start": m["Date"].min().date().isoformat() if len(m) else "",
        "period_end": m["Date"].max().date().isoformat() if len(m) else "",
        "local_rows": int(len(loc)),
        "yahoo_rows": int(len(y)),
        "yahoo_appended_rows": int(len(y_new)),
        "merged_rows": int(len(m)),
    }
    return m, meta


@st.cache_data(ttl=1200)
def load_master(symbol: str, source_mode: str) -> Tuple[pd.DataFrame, Dict]:
    sym = symbol.upper().strip()
    local_df = local_soxl_csv() if sym == "SOXL" else local_symbol_xlsx(sym)

    if source_mode == "Yahoo API only":
        m, meta = merge_auto(sym, pd.DataFrame())
    elif source_mode == "Local only":
        m = local_df.copy()
        meta = {
            "source": "local_only",
            "period_start": m["Date"].min().date().isoformat() if len(m) else "",
            "period_end": m["Date"].max().date().isoformat() if len(m) else "",
            "local_rows": int(len(m)),
            "merged_rows": int(len(m)),
        }
    else:
        m, meta = merge_auto(sym, local_df)

    if m.empty:
        return m, meta

    daily = yahoo_daily(sym)
    m = m.merge(daily[[c for c in ["Date", "entry_open", "close_moc", "high", "low"] if c in daily.columns]], on="Date", how="left", suffixes=("", "_y"))
    for c in ["entry_open", "close_moc", "high", "low"]:
        yc = f"{c}_y"
        if yc in m.columns:
            if c in m.columns:
                m[c] = m[c].fillna(m[yc])
            else:
                m[c] = m[yc]
            m = m.drop(columns=[yc])

    m = m.dropna(subset=["Date", "close_moc"]).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    if "entry_open" not in m.columns:
        m["entry_open"] = np.nan
    if "entry_30m" not in m.columns:
        m["entry_30m"] = np.nan

    m["prev_close"] = m["close_moc"].shift(1)
    m = m.dropna(subset=["prev_close"]).reset_index(drop=True)

    mode, trans = assign_modes(m["Date"], qqq_rsi_df())
    m["mode"] = mode.values
    m["is_aggressive"] = m["mode"] == "aggressive"

    a30 = m[m["entry_30m"].notna() & (m["entry_30m"] > 0)]
    ao = m[m["entry_open"].notna() & (m["entry_open"] > 0)]
    meta.update(
        {
            "period_30m_start": a30["Date"].min().date().isoformat() if len(a30) else "",
            "period_30m_end": a30["Date"].max().date().isoformat() if len(a30) else "",
            "period_open_start": ao["Date"].min().date().isoformat() if len(ao) else "",
            "period_open_end": ao["Date"].max().date().isoformat() if len(ao) else "",
            "entry30_days": int(len(a30)),
            "entryopen_days": int(len(ao)),
            "mode_transitions": int(len(trans)),
        }
    )
    return m, meta


def backtest(master: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, safe: float, agg: float, entry_mode: str, initial_capital: float, fee_bps: float, slip_bps: float, fx: float) -> Dict:
    d = master[(master["Date"] >= start) & (master["Date"] <= end)].copy().sort_values("Date").reset_index(drop=True)
    entry_col = "entry_30m" if entry_mode == "30m before close" else "entry_open"

    buy_pct = np.where(d["is_aggressive"].to_numpy(dtype=bool), agg / 100.0, safe / 100.0)
    buy_limit = floor2(d["prev_close"].to_numpy(dtype=float) * (1.0 + buy_pct))

    entry = pd.to_numeric(d[entry_col], errors="coerce").to_numpy(dtype=float)
    close_px = d["close_moc"].to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0)
    trade = valid & (entry <= buy_limit)

    gross = np.zeros(len(d), dtype=float)
    gross[trade] = close_px[trade] / entry[trade] - 1.0
    cost = (fee_bps + slip_bps) * 2.0 / 10000.0
    daily_ret = np.zeros(len(d), dtype=float)
    daily_ret[trade] = gross[trade] - cost

    equity = initial_capital * np.cumprod(1.0 + daily_ret)
    dd = equity / np.maximum.accumulate(equity) - 1.0

    d["entry_price"] = entry
    d["buy_limit"] = buy_limit
    d["trade"] = trade
    d["gross_ret"] = np.where(trade, gross, np.nan)
    d["net_ret"] = np.where(trade, daily_ret, np.nan)
    d["daily_ret"] = daily_ret
    d["equity"] = equity
    d["drawdown"] = dd
    d["year"] = d["Date"].dt.year
    d["month"] = d["Date"].dt.to_period("M").astype(str)

    tr = d[d["trade"]].copy()
    td = int(len(tr))
    wins = int((tr["net_ret"] > 0).sum())
    losses = int((tr["net_ret"] < 0).sum())
    wr = float((wins / td) * 100.0) if td else 0.0

    summary = {
        "period_start": d["Date"].min().date().isoformat() if len(d) else "",
        "period_end": d["Date"].max().date().isoformat() if len(d) else "",
        "trading_days": int(len(d)),
        "trade_days": td,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": wr,
        "return_pct": float((equity[-1] / initial_capital - 1.0) * 100.0) if len(equity) else 0.0,
        "mdd_pct": float(dd.min() * 100.0) if len(dd) else 0.0,
        "final_asset_usd": float(equity[-1]) if len(equity) else float(initial_capital),
        "final_asset_krw": float((equity[-1] if len(equity) else initial_capital) * fx),
    }

    yr_rows = []
    for y, g in d.groupby("year"):
        r = g["daily_ret"].to_numpy(dtype=float)
        eq = np.cumprod(1.0 + r)
        ddy = eq / np.maximum.accumulate(eq) - 1.0
        tg = g[g["trade"]]
        tdy = int(len(tg))
        wy = int((tg["net_ret"] > 0).sum())
        ly = int((tg["net_ret"] < 0).sum())
        wry = float((wy / tdy) * 100.0) if tdy else 0.0
        yr_rows.append({"year": int(y), "period_start": g["Date"].min().date().isoformat(), "period_end": g["Date"].max().date().isoformat(), "trading_days": int(len(g)), "trade_days": tdy, "wins": wy, "losses": ly, "win_rate_pct": wry, "year_return_pct": float((eq[-1] - 1.0) * 100.0), "mdd_pct": float(ddy.min() * 100.0)})

    mo_rows = []
    for m, g in d.groupby("month"):
        r = g["daily_ret"].to_numpy(dtype=float)
        eq = np.cumprod(1.0 + r)
        ddm = eq / np.maximum.accumulate(eq) - 1.0
        tg = g[g["trade"]]
        tdm = int(len(tg))
        wm = int((tg["net_ret"] > 0).sum())
        lm = int((tg["net_ret"] < 0).sum())
        wrm = float((wm / tdm) * 100.0) if tdm else 0.0
        mo_rows.append({"month": str(m), "trading_days": int(len(g)), "trade_days": tdm, "wins": wm, "losses": lm, "win_rate_pct": wrm, "month_return_comp_pct": float((eq[-1] - 1.0) * 100.0), "month_return_simple_pct": float(np.sum(r) * 100.0), "mdd_pct": float(ddm.min() * 100.0)})

    trades = tr[["Date", "mode", "prev_close", "buy_limit", "entry_price", "close_moc", "gross_ret", "net_ret", "equity"]].copy()
    trades["gross_ret_pct"] = trades["gross_ret"] * 100.0
    trades["net_ret_pct"] = trades["net_ret"] * 100.0

    return {"summary": summary, "daily": d, "trades": trades, "yearly": pd.DataFrame(yr_rows).sort_values("year"), "monthly": pd.DataFrame(mo_rows).sort_values("month")}


def norm(s: pd.Series) -> pd.Series:
    mn = s.min()
    mx = s.max()
    if np.isclose(mn, mx):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mn) / (mx - mn)


def optimize(master: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, entry_mode: str, safe_min: float, safe_max: float, agg_min: float, agg_max: float, step: float, objective: str, weights: Tuple[float, float, float, float], fee_bps: float, slip_bps: float, top_n: int) -> pd.DataFrame:
    d = master[(master["Date"] >= start) & (master["Date"] <= end)].copy().sort_values("Date").reset_index(drop=True)
    if d.empty:
        return pd.DataFrame()

    entry_col = "entry_30m" if entry_mode == "30m before close" else "entry_open"
    prev_close = d["prev_close"].to_numpy(dtype=float)
    close_px = d["close_moc"].to_numpy(dtype=float)
    is_aggr = d["is_aggressive"].to_numpy(dtype=bool)
    entry = pd.to_numeric(d[entry_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0)
    cost = (fee_bps + slip_bps) * 2.0 / 10000.0

    rows = []
    sv = np.round(np.arange(safe_min, safe_max + 1e-9, step), 10)
    av = np.round(np.arange(agg_min, agg_max + 1e-9, step), 10)
    for safe in sv:
        for agg in av:
            if agg <= safe:
                continue
            buy_pct = np.where(is_aggr, agg / 100.0, safe / 100.0)
            limit_px = floor2(prev_close * (1.0 + buy_pct))
            tr = valid & (entry <= limit_px)
            r = np.zeros(len(d), dtype=float)
            r[tr] = close_px[tr] / entry[tr] - 1.0 - cost
            eq = np.cumprod(1.0 + r)
            dd = eq / np.maximum.accumulate(eq) - 1.0
            td = int(tr.sum())
            if td > 0:
                wr = float((r[tr] > 0).sum() / td * 100.0)
            else:
                wr = 0.0
            rows.append({"safe_pct": float(safe), "agg_pct": float(agg), "trade_days": td, "win_rate_pct": wr, "return_pct": float((eq[-1] - 1.0) * 100.0), "mdd_pct": float(dd.min() * 100.0)})

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    if objective == "Max Return":
        out = out.sort_values(["return_pct", "win_rate_pct", "mdd_pct", "trade_days"], ascending=[False, False, False, False]).reset_index(drop=True)
        out["score"] = norm(out["return_pct"])
    else:
        w1, w2, w3, w4 = weights
        out["score"] = w1 * norm(out["win_rate_pct"]) + w2 * norm(out["return_pct"]) + w3 * norm(out["trade_days"]) + w4 * norm(out["mdd_pct"])
        out = out.sort_values(["score", "win_rate_pct", "return_pct", "trade_days", "mdd_pct"], ascending=[False, False, False, False, False]).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out.head(int(top_n)).copy()


def excel_bytes(summary: Dict, meta: Dict, params: Dict, daily: pd.DataFrame, trades: pd.DataFrame, yearly: pd.DataFrame, monthly: pd.DataFrame, opt_df: Optional[pd.DataFrame]) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        pd.DataFrame([summary]).to_excel(w, sheet_name="summary", index=False)
        pd.DataFrame([meta]).to_excel(w, sheet_name="data_meta", index=False)
        pd.DataFrame([params]).to_excel(w, sheet_name="params", index=False)
        yearly.to_excel(w, sheet_name="yearly", index=False)
        monthly.to_excel(w, sheet_name="monthly", index=False)
        daily.to_excel(w, sheet_name="daily", index=False)
        trades.to_excel(w, sheet_name="trades", index=False)
        if opt_df is not None and len(opt_df) > 0:
            opt_df.to_excel(w, sheet_name="optimization_top", index=False)
    return buf.getvalue()


def load_saved() -> List[Dict]:
    if SAVED_PARAM_PATH.exists():
        try:
            return json.loads(SAVED_PARAM_PATH.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_saved(rows: List[Dict]) -> None:
    SAVED_PARAM_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def fmt_krw(v: float) -> str:
    if abs(v) >= 100_000_000:
        return f"{v / 100_000_000:.2f} eok KRW"
    if abs(v) >= 10_000:
        return f"{v / 10_000:.0f} man KRW"
    return f"{v:,.0f} KRW"


def mode_on_date(master_dates: pd.Series, target_date: pd.Timestamp) -> str:
    uniq = pd.Index(pd.to_datetime(master_dates).dt.normalize().unique())
    all_dates = pd.Series(uniq.union(pd.Index([target_date])).sort_values())
    modes, _ = assign_modes(all_dates, qqq_rsi_df())
    mode_map = pd.Series(modes.values, index=all_dates.values)
    return str(mode_map.loc[target_date])


def build_order_ticket(master: pd.DataFrame, symbol: str, order_date: pd.Timestamp, safe_pct: float, agg_pct: float, available_cash_usd: float) -> Tuple[pd.DataFrame, Optional[str]]:
    prev_rows = master[master["Date"] < order_date].sort_values("Date")
    if prev_rows.empty:
        return pd.DataFrame(), "No previous trading day close found before selected order date."

    prev = prev_rows.iloc[-1]
    prev_date = pd.Timestamp(prev["Date"]).normalize()
    prev_close = float(prev["close_moc"])
    today_mode = mode_on_date(master["Date"], order_date)

    buy_pct = float(agg_pct if today_mode == "aggressive" else safe_pct)
    target_limit_30m = float(floor2(np.array([prev_close * (1.0 + buy_pct / 100.0)]))[0])
    qty = int(np.floor(available_cash_usd / target_limit_30m)) if target_limit_30m > 0 else 0
    est_notional = float(qty * target_limit_30m)
    est_cash_left = float(available_cash_usd - est_notional)

    ticket = pd.DataFrame(
        [
            {
                "symbol": symbol.upper(),
                "order_date": order_date.date().isoformat(),
                "prev_trading_day": prev_date.date().isoformat(),
                "prev_close": prev_close,
                "mode_today": today_mode,
                "buy_pct_today": buy_pct,
                "target_limit_30m": target_limit_30m,
                "available_cash_usd": float(available_cash_usd),
                "order_qty": qty,
                "est_notional_usd": est_notional,
                "est_cash_left_usd": est_cash_left,
                "order_note": "Limit buy near 30m-before-close, same-day MOC exit strategy",
            }
        ]
    )
    return ticket, None

def show_charts(res: Dict) -> None:
    d = res["daily"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["Date"], y=d["equity"], mode="lines", name="Equity"))
    fig.add_trace(go.Scatter(x=d["Date"], y=d["drawdown"] * 100.0, mode="lines", name="Drawdown %", yaxis="y2"))
    fig.update_layout(title="Equity and Drawdown", yaxis_title="USD", yaxis2=dict(title="DD%", overlaying="y", side="right"), height=420)
    st.plotly_chart(fig, use_container_width=True)

    m = res["monthly"]
    if len(m):
        fig_m = px.bar(m, x="month", y="month_return_comp_pct", title="Monthly Return (%)")
        st.plotly_chart(fig_m, use_container_width=True)

    t = res["trades"]
    if len(t):
        fig_h = px.histogram(t, x="net_ret_pct", nbins=40, title="Trade Return Distribution (%)")
        st.plotly_chart(fig_h, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="MOC Strategy Lab", page_icon="📈", layout="wide")
    st.title("Dongpa MOC Strategy Lab")
    st.caption("Limit buy with mode switch. Entry selectable: 30m-before-close OR session open.")

    if "safe_pct" not in st.session_state:
        st.session_state["safe_pct"] = -2.0
    if "agg_pct" not in st.session_state:
        st.session_state["agg_pct"] = 4.0

    saved = load_saved()

    with st.sidebar:
        st.header("Config")
        custom = st.text_input("Custom symbol")
        syms = DEFAULT_SYMBOLS.copy()
        if custom.strip():
            cu = custom.strip().upper()
            if cu not in syms:
                syms.insert(0, cu)
        symbol = st.selectbox("Symbol", syms)
        source_mode = st.selectbox("Data source", ["Auto (Local first + Yahoo extend)", "Yahoo API only", "Local only"])
        entry_mode = st.selectbox("Entry mode", ["30m before close", "Session open"])

        st.subheader("Quick preset")
        pnm = st.selectbox("Preset", list(PRESETS.keys()))
        if st.button("Apply preset"):
            s, a = PRESETS[pnm]
            st.session_state["safe_pct"] = float(s)
            st.session_state["agg_pct"] = float(a)
            st.rerun()

        safe_pct = st.number_input("Safe buy %", min_value=-20.0, max_value=20.0, step=0.1, key="safe_pct")
        agg_pct = st.number_input("Aggressive buy %", min_value=-20.0, max_value=20.0, step=0.1, key="agg_pct")
        initial_cap = st.number_input("Initial capital (USD)", min_value=1000.0, max_value=1_000_000_000.0, value=10_000.0, step=1000.0)
        fx_manual = st.number_input("USDKRW (0=auto)", min_value=0.0, max_value=5000.0, value=0.0, step=1.0)
        fee_bps = st.number_input("Fee bps per side", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
        slip_bps = st.number_input("Slippage bps per side", min_value=0.0, max_value=100.0, value=0.0, step=0.1)

    master, meta = load_master(symbol, source_mode)
    if master.empty:
        st.error("No data found for this symbol/source.")
        st.stop()

    ecol = "entry_30m" if entry_mode == "30m before close" else "entry_open"
    avail = master[master[ecol].notna() & (master[ecol] > 0)].copy()
    if avail.empty:
        st.error("No entry prices available for selected entry mode.")
        st.stop()

    mn = pd.Timestamp(avail["Date"].min())
    mx = pd.Timestamp(avail["Date"].max())

    c1, c2, c3 = st.columns(3)
    c1.info(f"Source: {meta.get('source','')}")
    c2.info(f"Backtest window: {mn.date()} ~ {mx.date()}")
    c3.info(f"Entry days ({entry_mode}): {len(avail):,}")

    if source_mode == "Yahoo API only" and entry_mode == "30m before close":
        st.warning("Yahoo 1h intraday limits 30m-entry history (about last 730 days).")

    s1, s2 = st.columns(2)
    with s1:
        start = st.date_input("Start", value=max(mn.date(), pd.Timestamp("2025-01-01").date()), min_value=mn.date(), max_value=mx.date())
    with s2:
        end = st.date_input("End", value=mx.date(), min_value=mn.date(), max_value=mx.date())

    if pd.Timestamp(start) > pd.Timestamp(end):
        st.error("Start must be <= End")
        st.stop()

    st.markdown("### Order Ticket (Today)")
    now_utc = pd.Timestamp.utcnow()
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    today_et = now_utc.tz_convert("America/New_York").normalize().tz_localize(None)
    min_order_date = (mn + pd.Timedelta(days=1)).date()
    default_order_date = max(today_et.date(), min_order_date)

    oc1, oc2 = st.columns(2)
    with oc1:
        order_date = st.date_input("Order date (US market date)", value=default_order_date, min_value=min_order_date)
    with oc2:
        order_cash = st.number_input("Available cash for today order (USD)", min_value=0.0, max_value=1_000_000_000.0, value=10_000.0, step=100.0)

    if st.button("Generate order ticket"):
        ticket_df, err = build_order_ticket(
            master=master,
            symbol=symbol,
            order_date=pd.Timestamp(order_date),
            safe_pct=float(safe_pct),
            agg_pct=float(agg_pct),
            available_cash_usd=float(order_cash),
        )
        if err:
            st.error(err)
        else:
            st.session_state["order_ticket_df"] = ticket_df

    if "order_ticket_df" in st.session_state:
        ticket = st.session_state["order_ticket_df"]
        st.dataframe(ticket, use_container_width=True)
        tr = ticket.iloc[0]
        tc1, tc2, tc3, tc4 = st.columns(4)
        tc1.metric("Mode today", str(tr["mode_today"]))
        tc2.metric("30m target limit", f"${float(tr['target_limit_30m']):,.2f}")
        tc3.metric("Order qty", f"{int(tr['order_qty']):,}")
        tc4.metric("Estimated notional", f"${float(tr['est_notional_usd']):,.2f}")
        st.download_button(
            "Download order ticket CSV",
            data=ticket.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{str(tr['symbol'])}_order_ticket_{str(tr['order_date'])}.csv",
            mime="text/csv",
        )

    if st.button("Run backtest", type="primary"):
        if agg_pct <= safe_pct:
            st.error("Aggressive % must be greater than Safe %")
            st.stop()
        fx = fx_manual if fx_manual > 0 else fx_usdkrw()
        result = backtest(master, pd.Timestamp(start), pd.Timestamp(end), float(safe_pct), float(agg_pct), entry_mode, float(initial_cap), float(fee_bps), float(slip_bps), float(fx))
        st.session_state["res"] = result
        st.session_state["ctx"] = {
            "symbol": symbol,
            "entry_mode": entry_mode,
            "safe_pct": float(safe_pct),
            "agg_pct": float(agg_pct),
            "start": str(start),
            "end": str(end),
            "fx": float(fx),
            "meta": meta,
        }

    if "res" in st.session_state and "ctx" in st.session_state:
        res = st.session_state["res"]
        ctx = st.session_state["ctx"]
        sm = res["summary"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Win rate", f"{sm['win_rate_pct']:.2f}%")
        k2.metric("Return", f"{sm['return_pct']:.2f}%")
        k3.metric("MDD", f"{sm['mdd_pct']:.2f}%")
        k4.metric("Final USD", f"${sm['final_asset_usd']:,.2f}")
        k5.metric("Final KRW", fmt_krw(sm["final_asset_krw"]))

        st.caption(f"{sm['period_start']} ~ {sm['period_end']} | trading_days={sm['trading_days']} trade_days={sm['trade_days']} wins/losses={sm['wins']}/{sm['losses']} | fx={ctx['fx']:.2f}")

        t0, t1, t2, t3, t4, t5 = st.tabs(["Charts", "Yearly", "Monthly", "Trades", "Data", "Optimization"])
        with t0:
            show_charts(res)
        with t1:
            st.dataframe(res["yearly"], use_container_width=True)
        with t2:
            st.dataframe(res["monthly"], use_container_width=True)
        with t3:
            st.dataframe(res["trades"], use_container_width=True)
        with t4:
            dsub = master[(master["Date"] >= pd.Timestamp(ctx["start"])) & (master["Date"] <= pd.Timestamp(ctx["end"]))].copy()
            st.dataframe(dsub, use_container_width=True)
            st.download_button("Download merged data CSV", dsub.to_csv(index=False).encode("utf-8-sig"), file_name=f"{ctx['symbol']}_merged_{ctx['start']}_{ctx['end']}.csv", mime="text/csv")

        with t5:
            c1, c2, c3 = st.columns(3)
            with c1:
                objective = st.selectbox("Objective", ["Max Return", "Weighted (win>ret>trades>mdd)"])
                top_n = st.number_input("Top N", min_value=5, max_value=200, value=20, step=5)
            with c2:
                safe_min = st.number_input("safe min", value=-8.0, step=0.1)
                safe_max = st.number_input("safe max", value=2.0, step=0.1)
                step = st.number_input("step", min_value=0.1, max_value=5.0, value=0.2, step=0.1)
            with c3:
                agg_min = st.number_input("agg min", value=-2.0, step=0.1)
                agg_max = st.number_input("agg max", value=12.0, step=0.1)

            w = (0.45, 0.30, 0.15, 0.10)
            if objective.startswith("Weighted"):
                w1, w2, w3, w4 = st.columns(4)
                w = (
                    w1.number_input("w_win", min_value=0.0, max_value=1.0, value=0.45, step=0.05),
                    w2.number_input("w_ret", min_value=0.0, max_value=1.0, value=0.30, step=0.05),
                    w3.number_input("w_trades", min_value=0.0, max_value=1.0, value=0.15, step=0.05),
                    w4.number_input("w_mdd", min_value=0.0, max_value=1.0, value=0.10, step=0.05),
                )

            if st.button("Find optimized params"):
                with st.spinner("Optimizing..."):
                    opt_df = optimize(master, pd.Timestamp(ctx["start"]), pd.Timestamp(ctx["end"]), ctx["entry_mode"], float(safe_min), float(safe_max), float(agg_min), float(agg_max), float(step), objective, w, float(fee_bps), float(slip_bps), int(top_n))
                st.session_state["opt_df"] = opt_df

            opt_df = st.session_state.get("opt_df")
            if isinstance(opt_df, pd.DataFrame) and len(opt_df) > 0:
                st.dataframe(opt_df, use_container_width=True)
                best = opt_df.iloc[0]
                st.success(f"Top1 safe={best['safe_pct']:.2f}% agg={best['agg_pct']:.2f}% return={best['return_pct']:.2f}% win={best['win_rate_pct']:.2f}% mdd={best['mdd_pct']:.2f}%")

                b1, b2 = st.columns(2)
                if b1.button("Apply Top1"):
                    st.session_state["safe_pct"] = float(best["safe_pct"])
                    st.session_state["agg_pct"] = float(best["agg_pct"])
                    st.rerun()
                sv_name = b2.text_input("Save name", value=f"{ctx['symbol']}_{ctx['entry_mode']}_top1")
                if b2.button("Save Top1"):
                    rows = load_saved()
                    rows.append({"name": sv_name, "symbol": ctx["symbol"], "entry_mode": ctx["entry_mode"], "safe_pct": float(best["safe_pct"]), "agg_pct": float(best["agg_pct"]), "start": ctx["start"], "end": ctx["end"], "objective": objective})
                    save_saved(rows)
                    st.success("Saved")

            if saved:
                nm = [f"{r['name']} | {r['symbol']} | {r['entry_mode']} | {r['safe_pct']}/{r['agg_pct']}" for r in saved]
                idx = st.selectbox("Saved sets", options=list(range(len(nm))), format_func=lambda i: nm[i])
                if st.button("Apply saved"):
                    row = saved[int(idx)]
                    st.session_state["safe_pct"] = float(row["safe_pct"])
                    st.session_state["agg_pct"] = float(row["agg_pct"])
                    st.rerun()

        xls = excel_bytes(
            sm,
            ctx["meta"],
            {
                "symbol": ctx["symbol"],
                "entry_mode": ctx["entry_mode"],
                "safe_pct": ctx["safe_pct"],
                "agg_pct": ctx["agg_pct"],
                "start": ctx["start"],
                "end": ctx["end"],
                "initial_capital": initial_cap,
                "fee_bps": fee_bps,
                "slip_bps": slip_bps,
                "fx": ctx["fx"],
            },
            res["daily"],
            res["trades"],
            res["yearly"],
            res["monthly"],
            st.session_state.get("opt_df"),
        )
        st.download_button(
            "Download backtest Excel",
            xls,
            file_name=f"{ctx['symbol']}_{ctx['entry_mode'].replace(' ','_')}_{ctx['start']}_{ctx['end']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


if __name__ == "__main__":
    main()
