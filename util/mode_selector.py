"""
================================================================================
File: util/mode_selector.py
Purpose: Determine trading mode based on RSI conditions (Dongpa Method)
Summary:
    - Original 2-mode system (Safe/Aggressive)
    - Extended 3-mode (Defensive/Safe/Aggressive) and 4-mode
      (Defensive/Safe/Aggressive/Super-Aggressive) via Zone×Direction matrix
    - Mode determination based on RSI position and direction
    - Compare 2-weeks-ago RSI vs 1-week-ago RSI
Dependencies: None
================================================================================
"""

from enum import Enum
from typing import Optional, Tuple
from dataclasses import dataclass


class TradingMode(Enum):
    """Trading mode enumeration"""
    DEFENSIVE = "defensive"               # Defensive mode (최방어)
    SAFE = "safe"                         # Safe mode (안전)
    AGGRESSIVE = "aggressive"             # Aggressive mode (공세)
    SUPER_AGGRESSIVE = "super_aggressive" # Super-aggressive mode (강공세)


@dataclass
class ModeParams:
    """Trading parameters for each mode"""
    buy_pct: float      # Buy threshold percentage
    sell_pct: float     # Sell target percentage
    stop_days: int      # Maximum holding days (stop loss trigger)
    tier_count: int     # Number of tiers for position sizing


# Default parameters from the Google Sheets / Web backtest
MODE_PARAMETERS = {
    TradingMode.SAFE: ModeParams(
        buy_pct=6.7,
        sell_pct=0.9,
        stop_days=35,
        tier_count=7
    ),
    TradingMode.AGGRESSIVE: ModeParams(
        buy_pct=4.0,
        sell_pct=4.47,
        stop_days=8,
        tier_count=7
    )
}


def determine_mode_original(
    rsi_2w_ago: float,
    rsi_1w_ago: float,
    current_mode: TradingMode
) -> Tuple[TradingMode, str]:
    """
    Determine trading mode using original 2-mode Dongpa method.

    Mode change conditions:

    To AGGRESSIVE (any one):
        1. RSI crosses above 50 (was <=50, now >50)
        2. RSI is in 50-60 range and rising
        3. RSI is below 35 and rising

    To SAFE (any one):
        1. RSI is above 65 and falling
        2. RSI is in 40-50 range and falling
        3. RSI crosses below 50 (was >=50, now <50)

    If no condition is met, maintain current mode.

    Args:
        rsi_2w_ago: RSI value from 2 weeks ago
        rsi_1w_ago: RSI value from 1 week ago
        current_mode: Current trading mode

    Returns:
        Tuple of (new_mode, reason_string)
    """
    rsi_change = rsi_1w_ago - rsi_2w_ago
    is_rising = rsi_change > 0
    is_falling = rsi_change < 0

    # Check aggressive mode conditions
    # Condition 1: RSI breaks above 50
    if rsi_2w_ago <= 50 and rsi_1w_ago > 50:
        return TradingMode.AGGRESSIVE, "RSI crossed above 50"

    # Condition 2: RSI in 50-60 range and rising
    if 50 <= rsi_2w_ago <= 60 and is_rising:
        return TradingMode.AGGRESSIVE, "RSI 50-60 rising"

    # Condition 3: RSI below 35 and rising
    if rsi_2w_ago <= 35 and is_rising:
        return TradingMode.AGGRESSIVE, "RSI below 35 rising"

    # Check safe mode conditions
    # Condition 1: RSI above 65 and falling
    if rsi_2w_ago >= 65 and is_falling:
        return TradingMode.SAFE, "RSI above 65 falling"

    # Condition 2: RSI in 40-50 range and falling
    if 40 <= rsi_2w_ago <= 50 and is_falling:
        return TradingMode.SAFE, "RSI 40-50 falling"

    # Condition 3: RSI breaks below 50
    if rsi_2w_ago >= 50 and rsi_1w_ago < 50:
        return TradingMode.SAFE, "RSI crossed below 50"

    # No condition met - maintain current mode
    return current_mode, "No change (conditions not met)"


# ---------------------------------------------------------------------------
#  3-mode / 4-mode  Zone × Direction matrix (dongpa_strategy_full_spec §7-8)
# ---------------------------------------------------------------------------

def _get_zone(rsi: float, zone_low: float, zone_high: float) -> str:
    """Classify RSI into high / mid / low zone."""
    if rsi >= zone_high:
        return "high"
    elif rsi >= zone_low:
        return "mid"
    return "low"


def determine_mode_3(
    rsi_2w_ago: float,
    rsi_1w_ago: float,
    current_mode: TradingMode,
    zone_low: float = 40.0,
    zone_high: float = 60.0,
    min_delta: float = 0.0,
) -> Tuple[TradingMode, str]:
    """
    3-mode Dongpa method — Zone × Direction matrix.

    Matrix (rsi_2w_ago determines zone):
                     Rising       Falling
      High (≥high)   AGG          DEFENSIVE
      Mid  (low~high) AGG         SAFE
      Low  (<low)    SAFE         DEFENSIVE

    Args:
        zone_low / zone_high: RSI boundaries (optimisable)
        min_delta: minimum |RSI change| to trigger mode switch (anti-whipsaw)
    """
    delta = rsi_1w_ago - rsi_2w_ago
    if abs(delta) < min_delta:
        return current_mode, "No change (delta below threshold)"

    is_rising = delta > 0
    zone = _get_zone(rsi_2w_ago, zone_low, zone_high)

    _MATRIX_3 = {
        ("high", True):  TradingMode.AGGRESSIVE,
        ("high", False): TradingMode.DEFENSIVE,
        ("mid",  True):  TradingMode.AGGRESSIVE,
        ("mid",  False): TradingMode.SAFE,
        ("low",  True):  TradingMode.SAFE,
        ("low",  False): TradingMode.DEFENSIVE,
    }

    new_mode = _MATRIX_3[(zone, is_rising)]
    direction = "rising" if is_rising else "falling"
    return new_mode, f"{zone}+{direction} → {new_mode.value}"


def determine_mode_4(
    rsi_2w_ago: float,
    rsi_1w_ago: float,
    current_mode: TradingMode,
    zone_low: float = 40.0,
    zone_high: float = 60.0,
    min_delta: float = 0.0,
) -> Tuple[TradingMode, str]:
    """
    4-mode Dongpa method — Zone × Direction matrix.

    Matrix (rsi_2w_ago determines zone):
                     Rising          Falling
      High (≥high)   SUPER_AGG       DEFENSIVE
      Mid  (low~high) AGG            SAFE
      Low  (<low)    AGG             DEFENSIVE

    Args:
        zone_low / zone_high: RSI boundaries (optimisable)
        min_delta: minimum |RSI change| to trigger mode switch (anti-whipsaw)
    """
    delta = rsi_1w_ago - rsi_2w_ago
    if abs(delta) < min_delta:
        return current_mode, "No change (delta below threshold)"

    is_rising = delta > 0
    zone = _get_zone(rsi_2w_ago, zone_low, zone_high)

    _MATRIX_4 = {
        ("high", True):  TradingMode.SUPER_AGGRESSIVE,
        ("high", False): TradingMode.DEFENSIVE,
        ("mid",  True):  TradingMode.AGGRESSIVE,
        ("mid",  False): TradingMode.SAFE,
        ("low",  True):  TradingMode.AGGRESSIVE,
        ("low",  False): TradingMode.DEFENSIVE,
    }

    new_mode = _MATRIX_4[(zone, is_rising)]
    direction = "rising" if is_rising else "falling"
    return new_mode, f"{zone}+{direction} → {new_mode.value}"


def determine_mode_n(
    rsi_2w_ago: float,
    rsi_1w_ago: float,
    current_mode: TradingMode,
    mode_count: int = 2,
    zone_low: float = 40.0,
    zone_high: float = 60.0,
    min_delta: float = 0.0,
) -> Tuple[TradingMode, str]:
    """Dispatcher: select determine_mode_2/3/4 based on mode_count."""
    if mode_count == 2:
        return determine_mode_original(rsi_2w_ago, rsi_1w_ago, current_mode)
    elif mode_count == 3:
        return determine_mode_3(rsi_2w_ago, rsi_1w_ago, current_mode,
                                zone_low, zone_high, min_delta)
    elif mode_count == 4:
        return determine_mode_4(rsi_2w_ago, rsi_1w_ago, current_mode,
                                zone_low, zone_high, min_delta)
    else:
        raise ValueError(f"mode_count must be 2, 3, or 4, got {mode_count}")


def get_mode_params(mode: TradingMode) -> ModeParams:
    """
    Get trading parameters for a given mode.

    Args:
        mode: Trading mode (SAFE or AGGRESSIVE)

    Returns:
        ModeParams dataclass with trading parameters
    """
    return MODE_PARAMETERS[mode]


def create_custom_mode_params(
    safe_params: dict,
    aggressive_params: dict
) -> dict:
    """
    Create custom mode parameters from dictionaries.

    Args:
        safe_params: Dict with keys: buy_pct, sell_pct, stop_days, tier_count
        aggressive_params: Dict with same keys

    Returns:
        Dict mapping TradingMode to ModeParams
    """
    return {
        TradingMode.SAFE: ModeParams(**safe_params),
        TradingMode.AGGRESSIVE: ModeParams(**aggressive_params)
    }


class ModeTracker:
    """
    Track mode changes over time and maintain history.
    """

    def __init__(self, initial_mode: TradingMode = TradingMode.SAFE):
        """
        Initialize mode tracker.

        Args:
            initial_mode: Starting mode (default SAFE)
        """
        self.current_mode = initial_mode
        self.history = []

    def update(
        self,
        date,
        rsi_2w_ago: float,
        rsi_1w_ago: float
    ) -> Tuple[TradingMode, str, bool]:
        """
        Update mode based on RSI values.

        Args:
            date: Current date
            rsi_2w_ago: RSI from 2 weeks ago
            rsi_1w_ago: RSI from 1 week ago

        Returns:
            Tuple of (new_mode, reason, changed_flag)
        """
        old_mode = self.current_mode
        new_mode, reason = determine_mode_original(
            rsi_2w_ago, rsi_1w_ago, self.current_mode
        )

        changed = (new_mode != old_mode)
        self.current_mode = new_mode

        self.history.append({
            'date': date,
            'rsi_2w_ago': rsi_2w_ago,
            'rsi_1w_ago': rsi_1w_ago,
            'old_mode': old_mode.value,
            'new_mode': new_mode.value,
            'reason': reason,
            'changed': changed
        })

        return new_mode, reason, changed

    def get_history_df(self):
        """Get mode history as DataFrame"""
        import pandas as pd
        return pd.DataFrame(self.history)


if __name__ == "__main__":
    # Test mode determination
    tracker = ModeTracker(TradingMode.SAFE)

    # Simulate some RSI scenarios
    test_cases = [
        ("Week 1", 48, 52),   # Should switch to aggressive (cross above 50)
        ("Week 2", 52, 55),   # Should stay aggressive (50-60 rising)
        ("Week 3", 55, 68),   # Should stay aggressive
        ("Week 4", 68, 62),   # Should switch to safe (above 65 falling)
        ("Week 5", 62, 58),   # Should stay safe
        ("Week 6", 58, 45),   # Should switch to safe (cross below 50)
        ("Week 7", 45, 42),   # Should stay safe (40-50 falling)
        ("Week 8", 30, 35),   # Should switch to aggressive (below 35 rising)
    ]

    print("Mode Determination Test:")
    print("-" * 60)
    for week, rsi_2w, rsi_1w in test_cases:
        mode, reason, changed = tracker.update(week, rsi_2w, rsi_1w)
        status = "CHANGED" if changed else "maintained"
        print(f"{week}: RSI {rsi_2w:.0f} -> {rsi_1w:.0f} | {mode.value:10} | {status} | {reason}")
