"""
================================================================================
File: backtest_soxl_last30min_moc_yearly.py
Purpose: Backtest SOXL same-day strategy with Dongpa mode switching and MOC sell
Summary:
    - Uses Dongpa original 2-mode weekly switching (safe/aggressive)
    - Buy limit by mode:
        * aggressive: prev_close * (1 + 0.04)
        * safe:       prev_close * (1 - 0.02)
    - Entry execution comparison:
        * Case A: column B `open`
        * Case B: column C `30min open`
    - Exit: same-day MOC using output/soxl_data.csv close
    - Reports yearly metrics for 2024, 2025, 2026
Dependencies: pandas, numpy
================================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from util.mode_selector import TradingMode, determine_mode_original
from util.rsi_calculator import calculate_rsi_wilder

ROOT = Path(__file__).resolve().parent
LAST30_PATH = ROOT / "raw data_min price" / "soxl_last30min_ver2.csv"
CLOSE_PATH = ROOT / "output" / "soxl_data.csv"
QQQ_PATH = ROOT / "output" / "qqq_data.csv"
OUT_DIR = ROOT / "output"
SUMMARY_OUT = OUT_DIR / "soxl_last30min_moc_dongpa_yearly_compare.csv"
TRADES_OUT = OUT_DIR / "soxl_last30min_moc_dongpa_trade_log.csv"
DAILY_OUT = OUT_DIR / "soxl_last30min_moc_dongpa_daily.csv"
MODE_OUT = OUT_DIR / "soxl_last30min_moc_dongpa_mode_transitions.csv"

YEARS = [2024, 2025, 2026]
MODE_BUY_PCT = {
    "aggressive": 0.04,
    "safe": -0.02,
}
EXEC_CASES = {
    "b_open": "open",
    "c_30min_open": "30min open",
}


def floor_2dp(x: pd.Series) -> pd.Series:
    return np.floor(x * 100.0) / 100.0


def load_master_data() -> pd.DataFrame:
    exec_df = pd.read_csv(LAST30_PATH)
    exec_df["Date"] = pd.to_datetime(exec_df["Date"]).dt.normalize()
    exec_df["px_b_open"] = pd.to_numeric(exec_df["open"], errors="coerce")
    exec_df["px_c_30min_open"] = pd.to_numeric(exec_df["30min open"], errors="coerce")
    exec_df = exec_df[["Date", "px_b_open", "px_c_30min_open"]].drop_duplicates("Date", keep="last")

    close_df = pd.read_csv(CLOSE_PATH)
    close_df["Date"] = pd.to_datetime(close_df["Date"]).dt.normalize()
    close_df["close_moc"] = pd.to_numeric(close_df["Close"], errors="coerce")
    close_df = close_df[["Date", "close_moc"]].dropna().drop_duplicates("Date", keep="last")

    merged = exec_df.merge(close_df, on="Date", how="inner").sort_values("Date").reset_index(drop=True)
    merged["prev_close"] = merged["close_moc"].shift(1)
    merged = merged.dropna(subset=["prev_close"]).reset_index(drop=True)
    return merged


def load_rsi_df() -> pd.DataFrame:
    qqq = pd.read_csv(QQQ_PATH)
    qqq["Date"] = pd.to_datetime(qqq["Date"]).dt.normalize()
    qqq["Close"] = pd.to_numeric(qqq["Close"], errors="coerce")
    qqq = qqq.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    weekly = qqq.set_index("Date")["Close"].resample("W-FRI").last().dropna()
    rsi = calculate_rsi_wilder(weekly, period=14)
    return pd.DataFrame({"week_end": rsi.index, "rsi": rsi.values})


def detect_initial_mode(rsi_df: pd.DataFrame, first_date: pd.Timestamp) -> TradingMode:
    mode = TradingMode.SAFE
    valid = rsi_df[rsi_df["week_end"] < first_date].sort_values("week_end")
    if len(valid) < 2:
        return mode
    for i in range(1, len(valid)):
        r2 = valid.iloc[i - 1]["rsi"]
        r1 = valid.iloc[i]["rsi"]
        if pd.isna(r1) or pd.isna(r2):
            continue
        mode, _ = determine_mode_original(r2, r1, mode)
    return mode


def get_mode_for_date(date: pd.Timestamp, rsi_df: pd.DataFrame, current: TradingMode) -> TradingMode:
    valid = rsi_df[rsi_df["week_end"] <= date]
    if len(valid) < 2:
        return current
    r1 = valid.iloc[-1]["rsi"]
    r2 = valid.iloc[-2]["rsi"]
    if pd.isna(r1) or pd.isna(r2):
        return current
    new_mode, _ = determine_mode_original(r2, r1, current)
    return new_mode


def assign_modes(dates: pd.Series, rsi_df: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    ordered_dates = pd.to_datetime(dates).sort_values().reset_index(drop=True)
    mode = detect_initial_mode(rsi_df, ordered_dates.iloc[0])
    last_week = None
    mode_list: List[str] = []
    transitions: List[Dict] = []

    for d in ordered_dates:
        week_key = d.strftime("%Y-%W")
        if week_key != last_week:
            before = mode
            mode = get_mode_for_date(d, rsi_df, mode)
            if mode != before:
                transitions.append({
                    "Date": d,
                    "from_mode": before.value,
                    "to_mode": mode.value,
                })
            last_week = week_key
        mode_list.append(mode.value)

    return pd.Series(mode_list), pd.DataFrame(transitions)


def simulate_case(master: pd.DataFrame, exec_col: str, exec_case: str, rsi_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = master.copy().sort_values("Date").reset_index(drop=True)
    df["exec_price"] = pd.to_numeric(df[exec_col], errors="coerce")

    mode_series, transitions = assign_modes(df["Date"], rsi_df)
    df["mode"] = mode_series.values

    df["buy_pct"] = np.where(df["mode"] == "aggressive", MODE_BUY_PCT["aggressive"], MODE_BUY_PCT["safe"])
    df["buy_limit"] = floor_2dp(df["prev_close"] * (1.0 + df["buy_pct"]))

    valid_exec = df["exec_price"].notna() & (df["exec_price"] > 0)
    df["trade"] = valid_exec & (df["exec_price"] <= df["buy_limit"])
    df["trade_ret"] = np.where(df["trade"], df["close_moc"] / df["exec_price"] - 1.0, np.nan)
    df["daily_ret"] = np.where(df["trade"], df["trade_ret"], 0.0)
    df["exec_case"] = exec_case

    if not transitions.empty:
        transitions["exec_case"] = exec_case

    return df, transitions


def summarize_year(df: pd.DataFrame, year: int, exec_case: str) -> dict:
    y = df[df["Date"].dt.year == year].copy()
    if y.empty:
        return {
            "exec_case": exec_case,
            "year": year,
            "period_start": "",
            "period_end": "",
            "trading_days": 0,
            "trade_days": 0,
            "trade_rate_pct": 0.0,
            "aggressive_days": 0,
            "safe_days": 0,
            "aggressive_trade_days": 0,
            "safe_trade_days": 0,
            "win_rate_pct": 0.0,
            "avg_trade_ret_pct": 0.0,
            "median_trade_ret_pct": 0.0,
            "year_return_pct": 0.0,
            "mdd_pct": 0.0,
        }

    eq = (1.0 + y["daily_ret"]).cumprod()
    dd = eq / eq.cummax() - 1.0

    trade_mask = y["trade"]
    trade_rets = y.loc[trade_mask, "trade_ret"]

    trade_days = int(trade_mask.sum())
    aggr_days = int((y["mode"] == "aggressive").sum())
    safe_days = int((y["mode"] == "safe").sum())
    aggr_trade_days = int(((y["mode"] == "aggressive") & y["trade"]).sum())
    safe_trade_days = int(((y["mode"] == "safe") & y["trade"]).sum())
    win_rate = float((trade_rets > 0).mean() * 100.0) if trade_days > 0 else 0.0
    avg_trade_ret = float(trade_rets.mean() * 100.0) if trade_days > 0 else 0.0
    med_trade_ret = float(trade_rets.median() * 100.0) if trade_days > 0 else 0.0

    return {
        "exec_case": exec_case,
        "year": year,
        "period_start": y["Date"].min().date().isoformat(),
        "period_end": y["Date"].max().date().isoformat(),
        "trading_days": int(len(y)),
        "trade_days": trade_days,
        "trade_rate_pct": float(trade_days / len(y) * 100.0),
        "aggressive_days": aggr_days,
        "safe_days": safe_days,
        "aggressive_trade_days": aggr_trade_days,
        "safe_trade_days": safe_trade_days,
        "win_rate_pct": win_rate,
        "avg_trade_ret_pct": avg_trade_ret,
        "median_trade_ret_pct": med_trade_ret,
        "year_return_pct": float((eq.iloc[-1] - 1.0) * 100.0),
        "mdd_pct": float(dd.min() * 100.0),
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    master = load_master_data()
    rsi_df = load_rsi_df()

    daily_rows = []
    trade_rows = []
    mode_rows = []
    summary_rows = []

    for exec_case, src_col in EXEC_CASES.items():
        exec_col = "px_b_open" if src_col == "open" else "px_c_30min_open"
        daily_df, mode_df = simulate_case(master, exec_col=exec_col, exec_case=exec_case, rsi_df=rsi_df)
        daily_rows.append(daily_df)
        if not mode_df.empty:
            mode_rows.append(mode_df)

        t = daily_df[daily_df["trade"]].copy()
        if not t.empty:
            t["ret_pct"] = t["trade_ret"] * 100.0
            trade_rows.append(
                t[["exec_case", "Date", "mode", "prev_close", "buy_limit", "exec_price", "close_moc", "ret_pct"]]
            )

        for year in YEARS:
            summary_rows.append(summarize_year(daily_df, year=year, exec_case=exec_case))

    summary = pd.DataFrame(summary_rows).sort_values(["year", "exec_case"]).reset_index(drop=True)
    summary.to_csv(SUMMARY_OUT, index=False, encoding="utf-8-sig")

    daily_all = pd.concat(daily_rows, ignore_index=True).sort_values(["exec_case", "Date"]).reset_index(drop=True)
    daily_all.to_csv(DAILY_OUT, index=False, encoding="utf-8-sig")

    if trade_rows:
        trades = pd.concat(trade_rows, ignore_index=True).sort_values(["exec_case", "Date"]).reset_index(drop=True)
    else:
        trades = pd.DataFrame(columns=["exec_case", "Date", "mode", "prev_close", "buy_limit", "exec_price", "close_moc", "ret_pct"])
    trades.to_csv(TRADES_OUT, index=False, encoding="utf-8-sig")

    if mode_rows:
        mode_transitions = pd.concat(mode_rows, ignore_index=True).sort_values(["exec_case", "Date"]).reset_index(drop=True)
    else:
        mode_transitions = pd.DataFrame(columns=["Date", "from_mode", "to_mode", "exec_case"])
    mode_transitions.to_csv(MODE_OUT, index=False, encoding="utf-8-sig")

    pivot_ret = summary.pivot(index="year", columns="exec_case", values="year_return_pct")

    print("=" * 100)
    print("SOXL same-day MOC backtest | Dongpa weekly mode switching")
    print(f"entry source: {LAST30_PATH} (B open vs C 30min open)")
    print(f"close source: {CLOSE_PATH}")
    print(f"mode source: {QQQ_PATH} (weekly RSI14)")
    print("=" * 100)
    print(summary.to_string(index=False))
    print("\nYear return comparison (%):")
    print(pivot_ret.to_string())
    print("\nSaved:")
    print(f"- {SUMMARY_OUT}")
    print(f"- {DAILY_OUT}")
    print(f"- {TRADES_OUT}")
    print(f"- {MODE_OUT}")


if __name__ == "__main__":
    main()
