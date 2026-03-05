"""
================================================================================
File: util/rsi_calculator.py
Purpose: Calculate RSI (Relative Strength Index) using Wilder method
Summary:
    - Wilder SMA-based RSI calculation for weekly data
    - Support for QQQ weekly RSI (14-week period)
    - Returns RSI series from price data
Dependencies: pandas, numpy
================================================================================
"""

import pandas as pd
import numpy as np
from typing import Union


def calculate_rsi_wilder(
    prices: pd.Series,
    period: int = 14
) -> pd.Series:
    """
    Calculate RSI using Wilder's smoothing method (SMA-based).

    This is the original RSI formula as proposed by J. Welles Wilder.
    Uses Simple Moving Average (SMA) for gain/loss averaging.

    Args:
        prices: Series of closing prices (daily or weekly)
        period: RSI lookback period (default 14)

    Returns:
        Series of RSI values (0-100 scale)
    """
    # Calculate price changes
    delta = prices.diff()

    # Separate gains and losses
    gains = delta.where(delta > 0, 0.0)
    losses = (-delta).where(delta < 0, 0.0)

    # Calculate average gains and losses using SMA
    avg_gain = gains.rolling(window=period, min_periods=period).mean()
    avg_loss = losses.rolling(window=period, min_periods=period).mean()

    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Handle division by zero (when avg_loss is 0)
    rsi = rsi.replace([np.inf, -np.inf], 100.0)

    return rsi


def calculate_rsi_ewm(
    prices: pd.Series,
    period: int = 14
) -> pd.Series:
    """
    Calculate RSI using Exponential Weighted Moving Average.

    Alternative RSI calculation using EWM smoothing.
    Some platforms use this variation.

    Args:
        prices: Series of closing prices
        period: RSI lookback period (default 14)

    Returns:
        Series of RSI values (0-100 scale)
    """
    delta = prices.diff()

    gains = delta.where(delta > 0, 0.0)
    losses = (-delta).where(delta < 0, 0.0)

    # Use EWM with alpha = 1/period (Wilder smoothing)
    avg_gain = gains.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))

    rsi = rsi.replace([np.inf, -np.inf], 100.0)

    return rsi


def get_weekly_close(
    daily_data: pd.DataFrame,
    date_col: str = 'Date',
    close_col: str = 'Close'
) -> pd.DataFrame:
    """
    Convert daily price data to weekly closing prices.

    Takes the last trading day of each week as the weekly close.

    Args:
        daily_data: DataFrame with daily OHLCV data
        date_col: Name of date column
        close_col: Name of close price column

    Returns:
        DataFrame with weekly dates and close prices
    """
    df = daily_data.copy()

    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(df[date_col])

    df = df.set_index(date_col)

    # Resample to weekly, taking last value (Friday close)
    weekly = df[close_col].resample('W-FRI').last()

    # Remove NaN values
    weekly = weekly.dropna()

    return weekly.reset_index()


if __name__ == "__main__":
    # Test with sample data
    import yfinance as yf

    # Download QQQ data
    qqq = yf.download("QQQ", start="2019-01-01", end="2025-07-01", interval="1wk")

    if not qqq.empty:
        rsi = calculate_rsi_wilder(qqq['Close'], period=14)
        print("Sample RSI values:")
        print(rsi.tail(10))
